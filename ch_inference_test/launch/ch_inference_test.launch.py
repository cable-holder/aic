from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from ch_inference_test.task_selection import parse_task_selection
from ch_milestones.config.randomization_config import RANDOMIZATION_DEFAULTS
from ch_milestones.config.scene_config import (
    BOARD_PART_DEFAULTS,
    CABLE_DEFAULTS,
    SPAWN_DEFAULTS,
    TASK_BOARD_DEFAULTS,
)


def argument(name, default):
    value = str(default).lower() if isinstance(default, bool) else str(default)
    return DeclareLaunchArgument(name, default_value=value)


def typed(name, value_type):
    return ParameterValue(LaunchConfiguration(name), value_type=value_type)


def parameter(name, default):
    if isinstance(default, (bool, int, float)):
        return typed(name, type(default))
    return LaunchConfiguration(name)


def selected_task_parameters(context):
    selection = parse_task_selection(LaunchConfiguration("task").perform(context))
    return {
        "task_id": LaunchConfiguration("task_id"),
        "task_cable_type": LaunchConfiguration("task_cable_type"),
        "cable_name": LaunchConfiguration("cable_name"),
        "plug_type": LaunchConfiguration("plug_type"),
        "plug_name": LaunchConfiguration("plug_name"),
        "port_type": selection.port_type,
        "port_name": selection.port_name,
        "target_module_name": selection.target_module_name,
        "time_limit": typed("time_limit", int),
    }


def scene_parameters():
    params = {
        "description_root": LaunchConfiguration("description_root"),
        "assets_root": LaunchConfiguration("assets_root"),
        "reset_timeout_seconds": typed("reset_timeout_seconds", float),
        "tf_timeout_seconds": typed("tf_timeout_seconds", float),
        "post_spawn_settle_seconds": typed("post_spawn_settle_seconds", float),
    }
    for name, default in SPAWN_DEFAULTS.items():
        params[name] = parameter(name, default)
    for name, default in TASK_BOARD_DEFAULTS.items():
        params[name] = parameter(name, default)
    for name, default in CABLE_DEFAULTS.items():
        params[name] = parameter(name, default)
    for name in BOARD_PART_DEFAULTS:
        params[f"{name}_present"] = typed(f"{name}_present", bool)
        params[f"{name}_translation"] = typed(f"{name}_translation", float)
        params[f"{name}_roll"] = typed(f"{name}_roll", float)
        params[f"{name}_pitch"] = typed(f"{name}_pitch", float)
        params[f"{name}_yaw"] = typed(f"{name}_yaw", float)
    return params


def randomization_parameters():
    return {
        name: parameter(name, value) for name, value in RANDOMIZATION_DEFAULTS.items()
    }


def scene_arguments():
    return [
        argument("description_root", "./aic_description"),
        argument("assets_root", "./aic_assets"),
        *(argument(name, value) for name, value in SPAWN_DEFAULTS.items()),
        *(argument(name, value) for name, value in TASK_BOARD_DEFAULTS.items()),
        *(argument(name, value) for name, value in CABLE_DEFAULTS.items()),
        argument("tf_timeout_seconds", 30.0),
        argument("post_spawn_settle_seconds", 1.0),
    ]


def board_part_arguments():
    args = []
    for name, values in BOARD_PART_DEFAULTS.items():
        present, translation, roll, pitch, yaw = values
        args += [
            argument(f"{name}_present", present),
            argument(f"{name}_translation", translation),
            argument(f"{name}_roll", roll),
            argument(f"{name}_pitch", pitch),
            argument(f"{name}_yaw", yaw),
        ]
    return args


def randomization_arguments():
    return [argument(name, value) for name, value in RANDOMIZATION_DEFAULTS.items()]


def launch_setup(context):
    task_params = selected_task_parameters(context)
    resetter = Node(
        package="ch_milestones",
        executable="ch_milestone_environment_resetter",
        name="ch_milestone_environment_resetter",
        output="screen",
        parameters=[
            {
                "use_sim_time": typed("use_sim_time", bool),
                **task_params,
                **scene_parameters(),
                **randomization_parameters(),
            }
        ],
    )
    runner = Node(
        package="ch_inference_test",
        executable="ch_inference_test_runner",
        name="ch_inference_test_runner",
        output="screen",
        parameters=[
            {
                "use_sim_time": typed("use_sim_time", bool),
                "episode_count": typed("episode_count", int),
                "randomize_target": typed("randomize_target", bool),
                "random_seed": typed("random_seed", int),
                "reset_before_task": typed("reset_before_task", bool),
                "clear_after_tasks": typed("clear_after_tasks", bool),
                "manage_model_lifecycle": typed("manage_model_lifecycle", bool),
                "cleanup_model_after_tasks": typed(
                    "cleanup_model_after_tasks", bool
                ),
                "model_transition_timeout_seconds": typed(
                    "model_transition_timeout_seconds", float
                ),
                "reset_service_timeout_seconds": typed(
                    "reset_service_timeout_seconds", float
                ),
                "action_timeout_padding_seconds": typed(
                    "action_timeout_padding_seconds", float
                ),
                "settle_seconds": typed("settle_seconds", float),
                **task_params,
            }
        ],
    )
    return [
        resetter,
        runner,
        RegisterEventHandler(
            OnProcessExit(
                target_action=runner,
                on_exit=[
                    EmitEvent(
                        event=Shutdown(reason="ch_inference_test_runner exited")
                    )
                ],
            )
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            argument("use_sim_time", "true"),
            argument("task", "all"),
            argument("task_id", "task_1"),
            argument("task_cable_type", "sfp_sc"),
            argument("cable_name", "cable_0"),
            argument("plug_type", "auto"),
            argument("plug_name", "auto"),
            argument("time_limit", 180),
            argument("episode_count", 1),
            argument("randomize_target", "true"),
            argument("random_seed", -1),
            argument("reset_before_task", "true"),
            argument("clear_after_tasks", "false"),
            argument("manage_model_lifecycle", "true"),
            argument("cleanup_model_after_tasks", "true"),
            argument("model_transition_timeout_seconds", 120.0),
            argument("reset_service_timeout_seconds", 300.0),
            argument("action_timeout_padding_seconds", 15.0),
            argument("settle_seconds", 1.0),
            argument("reset_timeout_seconds", 30.0),
            *scene_arguments(),
            *board_part_arguments(),
            *randomization_arguments(),
            OpaqueFunction(function=launch_setup),
        ]
    )
