import gc
import time
from pathlib import Path

import torch
from aic_model.policy import Policy
from aic_task_interfaces.msg import Task
from rclpy.node import Node

from ch_inference.commands import motion_update, pose_from_action
from ch_inference.completion import InsertionCompletion
from ch_inference.routing import parse_policy_routes, select_policy_route
from ch_inference.runtime import LeRobotRuntime
from ch_inference.schema import IMAGE_SHAPE, observation_frame, task_prompt


class RoutedVLAPolicy(Policy):
    def __init__(self, parent_node: Node):
        super().__init__(parent_node)
        self.device = self.param("vla_device", "auto")
        self.rate_hz = float(self.param("vla_rate_hz", 20.0))
        self.timeout = float(self.param("vla_timeout_seconds", 170.0))
        self.frame_id = self.param("vla_command_frame", "base_link")
        self.robot_type = self.param("vla_robot_type", "aic")
        self.prompt = self.param("vla_task_prompt", "")
        self.stop_on_event = bool(self.param("vla_stop_on_insertion_event", True))
        self.event_topic = self.param(
            "vla_insertion_event_topic", "/scoring/insertion_event"
        )
        self.cache_policies = bool(self.param("routed_cache_policies", False))
        width = int(self.param("vla_image_width", IMAGE_SHAPE[1]))
        height = int(self.param("vla_image_height", IMAGE_SHAPE[0]))
        self.image_shape = (height, width, 3)

        routes_file = self.param("routed_policy_paths_file", "")
        if not routes_file:
            raise ValueError("RoutedVLAPolicy requires routed_policy_paths_file")
        path = Path(str(routes_file)).expanduser()
        self.routes = parse_policy_routes(path.read_text())
        if not self.routes:
            raise ValueError(f"No policy routes found in {path}")

        self.active_route_key = None
        self.active_policy_path = None
        self.active_runtime = None
        self.runtime_cache = {}
        route_names = ", ".join(sorted(self.routes)) or "<none>"
        self.get_logger().info(
            f"Configured routed VLA policy with routes: {route_names}"
        )

    def param(self, name, default):
        self._parent_node.declare_parameter(name, default)
        return self._parent_node.get_parameter(name).value

    def _drop_active_runtime(self):
        self.active_route_key = None
        self.active_policy_path = None
        self.active_runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def runtime_for_task(self, task):
        route_key, policy_path = select_policy_route(task, self.routes)
        if self.cache_policies and route_key in self.runtime_cache:
            return route_key, policy_path, self.runtime_cache[route_key]
        if (
            not self.cache_policies
            and self.active_runtime is not None
            and self.active_route_key == route_key
            and self.active_policy_path == policy_path
        ):
            return route_key, policy_path, self.active_runtime

        if not self.cache_policies:
            self._drop_active_runtime()

        self.get_logger().info(
            f"Loading routed VLA policy route '{route_key}' from {policy_path}"
        )
        runtime = LeRobotRuntime(policy_path, self.device)
        self.get_logger().info(f"Loaded routed VLA policy route '{route_key}'")
        if self.cache_policies:
            self.runtime_cache[route_key] = runtime
        else:
            self.active_route_key = route_key
            self.active_policy_path = policy_path
            self.active_runtime = runtime
        return route_key, policy_path, runtime

    def activate(self):
        pass

    def insert_cable(self, task: Task, get_observation, move_robot, send_feedback):
        route_key, _, runtime = self.runtime_for_task(task)
        runtime.reset()
        prompt = self.prompt or task_prompt(task)
        completion = (
            InsertionCompletion(self._parent_node, self.event_topic)
            if self.stop_on_event
            else None
        )
        deadline = time.monotonic() + min(
            self.timeout, float(task.time_limit or self.timeout)
        )
        period = 1.0 / self.rate_hz
        send_feedback(f"stage:vla:{route_key}")

        try:
            while time.monotonic() < deadline:
                if completion is not None and completion.completed():
                    send_feedback("completed:insertion_event")
                    return True

                start = time.monotonic()
                observation = get_observation()
                if observation is None:
                    raise RuntimeError("No observation available for VLA inference")
                action = runtime.predict(
                    observation_frame(observation, self.image_shape),
                    prompt,
                    self.robot_type,
                )
                pose = pose_from_action(action)
                move_robot(
                    motion_update=motion_update(
                        pose, self.get_clock().now().to_msg(), self.frame_id
                    )
                )
                send_feedback("in progress")
                time.sleep(max(0.0, period - (time.monotonic() - start)))
        finally:
            if completion is not None:
                completion.close(self._parent_node)

        send_feedback("timeout")
        return False
