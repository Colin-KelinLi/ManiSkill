"""Task variants used by the F/T Haptic-ACT experiments (https://github.com/KelinLi-ReCAST/Haptic-ACT).

PegInsertionSideFT-v1   PegInsertionSide-v1 with 4 mm clearance instead of 3 mm, the box yaw fixed at pi/2 (only its
                        position is random), the wrist camera tilted by -40 deg and the base camera moved to the
                        viewpoint of the human-render camera.
PickCubeVisGoal-v1      PickCube-v1 on the Panda with wrist camera, a cube half-size drawn from [1.5, 2.8] cm at
                        every reconfiguration, and the random goal drawn as a green sphere that the sensor cameras
                        see (upstream shows it only to the human-render camera).
PickCubeVisGoalThr3-v1  The same scene, with success counted within 3 cm of the goal instead of 2.5 cm.

StackCube-v1 and PushCube-v1 are used unchanged. Every variant keeps the random-number calls of the task it is
derived from, in the same order, so that a given seed produces the same episode as in the released datasets."""
from __future__ import annotations

import numpy as np
import sapien
import torch

from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

PEG_ENV_ID = "PegInsertionSideFT-v1"
PICKCUBE_ENV_ID = "PickCubeVisGoal-v1"
PICKCUBE_THR3_ENV_ID = "PickCubeVisGoalThr3-v1"


@register_env(PEG_ENV_ID, max_episode_steps=100)
class PegInsertionSideFTEnv(PegInsertionSideEnv):
    _clearance = 0.004
    # Pitch of the wrist camera about its own y axis. The stock hand camera looks straight down the gripper axis,
    # so once the peg is grasped its shaft fills the image and the hole is never visible.
    HAND_CAMERA_TILT_DEG = -40.0
    BOX_YAW = np.pi / 2  # the centre of the upstream yaw range pi/2 +- pi/8, so the hole axis is world +y

    def __init__(self, *args, sensor_configs=None, **kwargs):
        # The hand camera belongs to the agent, whose sensor configs are applied after the task's defaults, so
        # the tilt is passed as a default override. A pose given by the caller still wins.
        sensor_configs = dict(sensor_configs or {})
        hand_camera = dict(sensor_configs.get("hand_camera", {}))
        half_angle = np.deg2rad(self.HAND_CAMERA_TILT_DEG) / 2
        hand_camera.setdefault("pose", sapien.Pose(p=[0, 0, 0], q=[np.cos(half_angle), 0.0, np.sin(half_angle), 0.0]))
        sensor_configs["hand_camera"] = hand_camera
        super().__init__(*args, sensor_configs=sensor_configs, **kwargs)

    @property
    def _default_sensor_configs(self):
        # Viewpoint and field of view of the human-render camera, so policy images and recorded videos share
        # the framing.
        pose = sapien_utils.look_at([0.5, -0.5, 0.8], [0.05, -0.1, 0.4])
        return [CameraConfig("base_camera", pose, 128, 128, 1, 0.01, 100)]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # Upstream PegInsertionSideEnv._initialize_episode with the box yaw fixed. The random box-yaw draw is
        # removed rather than overwritten afterwards, which keeps the later random draws (robot qpos noise) equal
        # to those of the recorded episodes.
        from mani_skill.envs.utils import randomization

        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            xy = randomization.uniform(low=torch.tensor([-0.1, -0.3]), high=torch.tensor([0.1, 0]), size=(b, 2))
            pos = torch.zeros((b, 3))
            pos[:, :2] = xy
            pos[:, 2] = self.peg_half_sizes[env_idx, 2]
            quat = randomization.random_quaternions(
                b, self.device, lock_x=True, lock_y=True, bounds=(np.pi / 2 - np.pi / 3, np.pi / 2 + np.pi / 3)
            )
            self.peg.set_pose(Pose.create_from_pq(pos, quat))

            xy = randomization.uniform(low=torch.tensor([-0.05, 0.2]), high=torch.tensor([0.05, 0.4]), size=(b, 2))
            pos = torch.zeros((b, 3))
            pos[:, :2] = xy
            pos[:, 2] = self.peg_half_sizes[env_idx, 0]
            quat = torch.zeros((b, 4))
            quat[:, 0] = np.cos(self.BOX_YAW / 2)
            quat[:, 3] = np.sin(self.BOX_YAW / 2)
            self.box.set_pose(Pose.create_from_pq(pos, quat))

            qpos = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, -np.pi / 4, 0.04, 0.04])
            qpos = self._episode_rng.normal(0, 0.02, (b, len(qpos))) + qpos
            qpos[:, -2:] = 0.04
            self.agent.robot.set_qpos(qpos)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))


@register_env(PICKCUBE_ENV_ID, max_episode_steps=50)
class PickCubeVisGoalEnv(PickCubeEnv):
    SUPPORTED_ROBOTS = [*PickCubeEnv.SUPPORTED_ROBOTS, "panda_wristcam"]
    # Bounded so that the Panda gripper (8 cm maximum opening) can always close on the cube.
    cube_half_size_range = (0.015, 0.028)
    sensor_camera_resolution = (480, 480)

    def __init__(self, *args, robot_uids="panda_wristcam", **kwargs):
        # The wrist camera is defined by the agent, so its resolution is defaulted here to match base_camera.
        if robot_uids == "panda_wristcam":
            sensor_configs = dict(kwargs.pop("sensor_configs", None) or {})
            width, height = self.sensor_camera_resolution
            sensor_configs.setdefault("hand_camera", dict(width=width, height=height))
            kwargs["sensor_configs"] = sensor_configs
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=self.sensor_cam_eye_pos, target=self.sensor_cam_target_pos)
        width, height = self.sensor_camera_resolution
        return [CameraConfig("base_camera", pose, width, height, np.pi / 2, 0.01, 100)]

    def _load_scene(self, options: dict):
        # A new cube size on every reconfiguration, drawn from the episode RNG so that it follows the seed.
        low, high = self.cube_half_size_range
        self.cube_half_size = float(self._batched_episode_rng[0].uniform(low, high))
        super()._load_scene(options)
        # Upstream hides the goal sphere from the sensor cameras; un-hide it so that the images show the target.
        if self.goal_site not in self._hidden_objects:
            raise RuntimeError("goal_site expected in _hidden_objects; PickCube's goal construction changed")
        self._hidden_objects.remove(self.goal_site)


@register_env(PICKCUBE_THR3_ENV_ID, max_episode_steps=50)
class PickCubeVisGoalThr3Env(PickCubeVisGoalEnv):
    """Same scene and same 2.5 cm goal sphere (goal_thresh still sizes the marker, so the images are identical);
    success counts the cube within SUCCESS_THRESH of the goal. The robot-static condition is unchanged."""

    SUCCESS_THRESH = 0.03

    def evaluate(self):
        info = super().evaluate()
        placed = torch.linalg.norm(self.goal_site.pose.p - self.cube.pose.p, axis=1) <= self.SUCCESS_THRESH
        info["is_obj_placed"] = placed
        info["success"] = placed & info["is_robot_static"]
        return info
