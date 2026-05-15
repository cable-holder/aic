import random
import sys
import threading
import time

import rclpy
from aic_task_interfaces.action import InsertCable
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from ch_milestones.config.task_config import (
    declare_task_parameters,
    task_from_parameters,
    task_prompt,
    task_sequence_size,
)
from ch_milestones.environment.reset_client import ResetClient


class InferenceTestRunner(Node):
    def __init__(self):
        super().__init__("ch_inference_test_runner")
        self.declare_parameter("episode_count", 1)
        self.declare_parameter("randomize_target", True)
        self.declare_parameter("random_seed", -1)
        self.declare_parameter("reset_before_task", True)
        self.declare_parameter("clear_after_tasks", False)
        self.declare_parameter("manage_model_lifecycle", True)
        self.declare_parameter("cleanup_model_after_tasks", True)
        self.declare_parameter("model_transition_timeout_seconds", 120.0)
        self.declare_parameter("reset_service_timeout_seconds", 300.0)
        self.declare_parameter("action_timeout_padding_seconds", 15.0)
        self.declare_parameter("settle_seconds", 1.0)
        declare_task_parameters(self)

        seed = self.get_parameter("random_seed").value
        self.target_rng = random.Random(None if seed < 0 else seed)
        self.task_index = 0
        self.change_state = self.create_client(ChangeState, "/aic_model/change_state")
        self.insert_cable = ActionClient(self, InsertCable, "/insert_cable")
        self.resetter = ResetClient(self)

    def run(self):
        self.get_logger().info(
            f"Task target pool contains {task_sequence_size(self)} target(s); "
            f"randomize_target={self.get_parameter('randomize_target').value}"
        )
        configured = False
        active = False
        try:
            if self.get_parameter("manage_model_lifecycle").value:
                self.transition(Transition.TRANSITION_CONFIGURE)
                configured = True
                self.transition(Transition.TRANSITION_ACTIVATE)
                active = True

            for episode in range(self.get_parameter("episode_count").value):
                task_index = self.next_task_index()
                task = task_from_parameters(self, task_index)
                self.get_logger().info(
                    f"Starting inference test episode {episode}; "
                    f"target #{task_index}: {task_prompt(task)}"
                )
                if self.get_parameter("reset_before_task").value:
                    self.resetter.reset(
                        self.get_parameter("reset_service_timeout_seconds").value,
                        task_index,
                    )
                result = self.run_task(task)
                self.get_logger().info(f"InsertCable result: {result}")
                time.sleep(self.get_parameter("settle_seconds").value)

            if self.get_parameter("clear_after_tasks").value:
                self.resetter.clear(
                    self.get_parameter("reset_service_timeout_seconds").value
                )
        finally:
            if self.get_parameter("manage_model_lifecycle").value:
                if active:
                    self.transition(Transition.TRANSITION_DEACTIVATE)
                if configured and self.get_parameter("cleanup_model_after_tasks").value:
                    self.transition(Transition.TRANSITION_CLEANUP)

    def next_task_index(self):
        if self.get_parameter("randomize_target").value:
            return self.target_rng.randrange(task_sequence_size(self))
        task_index = self.task_index
        self.task_index += 1
        return task_index

    def transition(self, transition_id: int):
        timeout = self.get_parameter("model_transition_timeout_seconds").value
        if not self.change_state.wait_for_service(timeout_sec=timeout):
            raise TimeoutError("/aic_model/change_state is not available")
        request = ChangeState.Request()
        request.transition.id = transition_id
        response = self.await_future(
            self.change_state.call_async(request), timeout, "lifecycle transition"
        )
        if not response.success:
            raise RuntimeError(f"Lifecycle transition {transition_id} failed")

    def run_task(self, task):
        if not self.insert_cable.wait_for_server(timeout_sec=30.0):
            raise TimeoutError("/insert_cable action server is not available")
        goal = InsertCable.Goal()
        goal.task = task
        goal_handle = self.await_future(
            self.insert_cable.send_goal_async(goal, feedback_callback=self.feedback),
            30.0,
            "send InsertCable goal",
        )
        if not goal_handle.accepted:
            raise RuntimeError("InsertCable goal was rejected")
        timeout = (
            task.time_limit
            + self.get_parameter("action_timeout_padding_seconds").value
        )
        try:
            wrapped = self.await_future(
                goal_handle.get_result_async(), timeout, "InsertCable result"
            )
        except TimeoutError:
            self.cancel_goal(goal_handle)
            raise
        result = {
            "status": wrapped.status,
            "success": wrapped.result.success,
            "message": wrapped.result.message,
        }
        if not wrapped.result.success:
            raise RuntimeError(f"InsertCable failed: {wrapped.result.message}")
        return result

    def cancel_goal(self, goal_handle):
        self.get_logger().warn("Canceling InsertCable goal after timeout")
        response = self.await_future(
            goal_handle.cancel_goal_async(), 30.0, "cancel InsertCable goal"
        )
        if not response.goals_canceling:
            self.get_logger().warn("InsertCable goal was not accepted for cancellation")

    def feedback(self, msg):
        self.get_logger().info(msg.feedback.message)

    def await_future(self, future, timeout_sec: float, label: str):
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            raise TimeoutError(f"Timed out waiting for {label}")
        return future.result()


def ros_args_with_defaults(args):
    argv = list(sys.argv if args is None else args)
    joined = " ".join(argv)
    defaults = []
    if "use_sim_time:=" not in joined:
        defaults += ["-p", "use_sim_time:=true"]
    if not defaults:
        return argv
    return argv + defaults if "--ros-args" in argv else argv + ["--ros-args"] + defaults


def main(args=None):
    rclpy.init(args=ros_args_with_defaults(args))
    runner = InferenceTestRunner()
    executor = MultiThreadedExecutor()
    executor.add_node(runner)
    errors = []

    def worker():
        try:
            runner.run()
        except BaseException as exc:
            errors.append(exc)
            runner.get_logger().error(f"{type(exc).__name__}: {exc}")
        finally:
            executor.shutdown()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    thread.join()
    runner.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    if errors:
        raise errors[0]
