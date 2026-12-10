"""lerobot async robot_client + LeRobotDataset recording, so remote-policy (e.g. pi05 on the lab GPU) rollouts
can be analysed like lerobot-rollout ones.

Same flags as `python -m lerobot.async_inference.robot_client`, plus:
  --repo_id local/rollout_pi05_30k   (a date-time tag is appended)
  --num_episodes 10 --episode_time_s 30 --reset_time_s 10
Keys: → / n end the episode early, ← / r re-record it, Esc / q stop.

Each control tick records the current observation and the action actually sent to the robot (after
max_relative_target clipping). While the action queue is empty the robot holds and the recorded action is the
last one sent. During the reset no actions run and no observations go to the server; the queue is cleared and
the next episode starts with a must-go observation.

Home: the joint positions read at connect. After every episode (including the last) the arm interpolates back
there over 3 s before the reset timer, so put the arm in the start pose before launching.
"""

import sys
import threading
import time
from datetime import datetime

import draccus

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.robot_client import RobotClient
from lerobot.async_inference.helpers import TimedObservation
from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener


def pop_args(argv: list[str]) -> tuple[dict[str, str], list[str]]:
    mine = {"repo_id": "local/rollout_remote", "num_episodes": "10", "episode_time_s": "30", "reset_time_s": "10"}
    rest = []
    it = iter(argv)
    for a in it:
        key = a.lstrip("-").split("=", 1)[0]
        if key in mine:
            mine[key] = a.split("=", 1)[1] if "=" in a else next(it)
        else:
            rest.append(a)
    return mine, rest


class RecordingClient(RobotClient):
    def setup_dataset(self, repo_id: str) -> None:
        features = combine_feature_dicts(
            hw_to_dataset_features(self.robot.action_features, ACTION),
            hw_to_dataset_features(self.robot.observation_features, OBS_STR),
        )
        repo_id = f"{repo_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.dataset = LeRobotDataset.create(
            repo_id, self.config.fps, features=features, robot_type=self.robot.name,
            image_writer_threads=4 * len(self.robot.cameras),
        )
        self.logger.info(f"Recording to {self.dataset.root}")
        # like lerobot-rollout: the pose at connect is "home", the arm goes back there after every episode
        self.home = {k: v for k, v in self.robot.get_observation().items() if k.endswith(".pos")}
        self.logger.info(f"Home position: { {k: round(v, 1) for k, v in self.home.items()} }")

    def start(self) -> bool:
        """Upstream start() blocks while the server loads the policy (~70 s for pi05). The dock drops the
        CH343 serial port after a few idle seconds, so keep reading the motor bus until it returns."""
        done = threading.Event()

        def keepalive() -> None:
            while not done.wait(0.5):
                try:
                    self.robot.bus.sync_read("Present_Position")
                except Exception as e:  # noqa: BLE001 - keep trying; the real read after start() reports it
                    self.logger.warning(f"Serial keepalive read failed: {e}")

        t = threading.Thread(target=keepalive, daemon=True)
        t.start()
        try:
            return super().start()
        finally:
            done.set()
            t.join(timeout=2)

    def go_home(self, duration_s: float = 3.0, hz: int = 50) -> None:
        cur = {k: v for k, v in self.robot.get_observation().items() if k in self.home}
        steps = max(int(duration_s * hz), 1)
        for i in range(1, steps + 1):
            t = i / steps
            self.robot.send_action({k: cur[k] * (1 - t) + self.home[k] * t for k in cur})
            time.sleep(1 / hz)

    def start_sender(self) -> None:
        """Send observations on a separate thread. Upstream sends inline in the control loop, and a ~1.8 MB
        observation over Tailscale blocks it for hundreds of ms (measured ~21 fps instead of 30). Here the loop
        only hands over its latest observation; the sender sends whichever is newest when it is free."""
        self._outbox: tuple[dict, str] | None = None
        self._outbox_cv = threading.Condition()

        def loop() -> None:
            while self.running:
                with self._outbox_cv:
                    while self._outbox is None and self.running:
                        self._outbox_cv.wait(timeout=0.1)
                    item, self._outbox = self._outbox, None
                if item is not None:
                    self.send_obs(*item)

        self._sender = threading.Thread(target=loop, daemon=True)
        self._sender.start()

    def queue_obs(self, raw_obs: dict, task: str) -> None:
        with self._outbox_cv:
            self._outbox = (raw_obs, task)  # replaces an unsent older one
            self._outbox_cv.notify()

    def send_obs(self, raw_obs: dict, task: str) -> None:
        obs = dict(raw_obs, task=task)
        with self.latest_action_lock:
            latest_action = self.latest_action
        timed = TimedObservation(timestamp=time.time(), observation=obs, timestep=max(latest_action, 0))
        with self.action_queue_lock:
            timed.must_go = self.must_go.is_set() and self.action_queue.empty()
        self.send_observation(timed)
        if timed.must_go:
            self.must_go.clear()

    def run_episode(self, task: str, seconds: float, events: dict) -> int:
        dt, n, last_action = self.config.environment_dt, 0, None
        t_end = float("inf")  # the episode clock starts with the first action (the server may still be loading)
        while self.running and time.perf_counter() < t_end and not events["exit_early"]:
            t0 = time.perf_counter()
            obs = self.robot.get_observation()
            if self.actions_available():
                if last_action is None:
                    t_end = time.perf_counter() + seconds
                last_action = self.control_loop_action()
            if self._ready_to_send_observation():
                self.queue_obs(obs, task)
            if last_action is not None:  # skip the start-up frames before the first chunk arrives
                frame = {
                    **build_dataset_frame(self.dataset.features, obs, prefix=OBS_STR),
                    **build_dataset_frame(self.dataset.features, last_action, prefix=ACTION),
                    "task": task,
                }
                self.dataset.add_frame(frame)
                n += 1
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        events["exit_early"] = False
        return n

    def pause(self) -> None:
        with self._outbox_cv:
            self._outbox = None
        with self.action_queue_lock:
            while not self.action_queue.empty():
                self.action_queue.get_nowait()
        self.must_go.set()

    def record(self, task: str, num_episodes: int, episode_s: float, reset_s: float) -> None:
        self.start_barrier.wait()
        self.start_sender()
        listener, events = init_keyboard_listener()
        try:
            done = 0
            while done < num_episodes and self.running and not events["stop_recording"]:
                self.logger.info(f"Episode {done + 1}/{num_episodes} - running policy")
                n = self.run_episode(task, episode_s, events)
                self.pause()
                self.logger.info("Returning home")
                self.go_home()
                if events["rerecord_episode"]:
                    events["rerecord_episode"] = False
                    self.dataset.clear_episode_buffer()
                    self.logger.info("Re-recording episode")
                elif n == 0:
                    self.logger.info("No frames recorded (no actions arrived yet?), episode skipped")
                else:
                    self.dataset.save_episode()
                    done += 1
                    self.logger.info(f"Saved episode {done} ({n} frames)")
                if done < num_episodes and not events["stop_recording"]:
                    self.logger.info(f"Reset the scene - {reset_s:.0f}s (→ to skip)")
                    t_end = time.perf_counter() + reset_s
                    last_read = 0.0
                    while time.perf_counter() < t_end and not events["exit_early"] and not events["stop_recording"]:
                        if time.perf_counter() - last_read > 0.5:  # keep the serial port alive (dock drops it idle)
                            self.robot.bus.sync_read("Present_Position")
                            last_read = time.perf_counter()
                        time.sleep(0.05)
                    events["exit_early"] = False
                    self.pause()
        finally:
            if listener is not None:
                listener.stop()
            self.dataset.finalize()
            self.logger.info(f"Dataset: {self.dataset.root}")


def main() -> None:
    mine, rest = pop_args(sys.argv[1:])
    cfg = draccus.parse(RobotClientConfig, args=rest)
    client = RecordingClient(cfg)
    client.setup_dataset(mine["repo_id"])
    if not client.start():
        return
    receiver = threading.Thread(target=client.receive_actions, daemon=True)
    receiver.start()
    try:
        client.record(cfg.task, int(mine["num_episodes"]), float(mine["episode_time_s"]), float(mine["reset_time_s"]))
    finally:
        client.stop()
        receiver.join(timeout=5)


if __name__ == "__main__":
    register_third_party_plugins()
    main()
