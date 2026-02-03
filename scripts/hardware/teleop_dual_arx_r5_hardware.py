import tyro
from xrobotoolkit_teleop.hardware.arx_r5_teleop_controller_XXXXX import (
    DEFAULT_ARX_R5_MANIPULATOR_CONFIG,  # 单臂配置
    DEFAULT_ARX_R5_URDF_PATH,           # 单臂URDF
    DEFAULT_DUAL_ARX_R5_MANIPULATOR_CONFIG,
    DEFAULT_DUAL_ARX_R5_URDF_PATH,
    ARXR5TeleopController,
)


def main(
    robot_urdf_path: str = DEFAULT_ARX_R5_URDF_PATH,
    scale_factor: float = 1.5,
    enable_camera: bool = True,
    enable_log_data: bool = True,
    visualize_placo: bool = True,
    control_rate_hz: int = 50,
    log_dir: str = "logs/arx_r5_carpet_fold_0122",
    can_port: str = "can1", 

):
    """
    Main function to run the ARX R5 teleoperation.
    """
    single_can_ports = {"right_arm": can_port}
    controller = ARXR5TeleopController(
        robot_urdf_path=robot_urdf_path,
        manipulator_config=DEFAULT_ARX_R5_MANIPULATOR_CONFIG,
        can_ports=single_can_ports, 
        scale_factor=scale_factor,
        enable_camera=enable_camera,
        enable_log_data=enable_log_data,
        visualize_placo=visualize_placo,
        control_rate_hz=control_rate_hz,
        log_dir=log_dir,
    )
    controller.run()


if __name__ == "__main__":
    tyro.cli(main)
