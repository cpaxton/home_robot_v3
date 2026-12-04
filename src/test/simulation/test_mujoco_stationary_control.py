import mujoco
import numpy as np

from emet.simulation.mujoco_stationary_control import compute_stationary_ctrl_vector


def test_nonzero_mobile_joint_positions_produce_zero_idle_velocities():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
            <worldbody>
                <body>
                    <joint name="slide" type="slide" axis="1 0 0"/>
                    <joint name="yaw" axis="0 0 1"/>
                    <geom size="0.1"/>
                </body>
                <body>
                    <joint name="arm"/>
                    <geom size="0.1"/>
                </body>
            </worldbody>
            <actuator>
                <velocity name="mobile_forward" joint="slide" kv="1000"/>
                <velocity name="mobile_yaw" joint="yaw" kv="1500"/>
                <position name="arm_servo" joint="arm" kv="10"/>
            </actuator>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    data.qpos[:] = [1.8, -0.8, 0.5]

    np.testing.assert_array_equal(compute_stationary_ctrl_vector(model, data), [0.0, 0.0, 0.5])
