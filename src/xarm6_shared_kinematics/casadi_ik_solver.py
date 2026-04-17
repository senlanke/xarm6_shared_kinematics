from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np


def _sanitize_sys_path_for_pinocchio() -> None:
    sys.path = [p for p in sys.path if "/opt/ros" not in p]


class XArm6CasadiIKSolver:
    def __init__(self, ee_frame: str = "ee_site") -> None:
        self.frame_name = str(ee_frame)
        self.arm = None
        self.model = None
        self.data = None
        self.cmodel = None
        self.cdata = None
        self._casadi = None
        self._pin = None
        self._cpin = None
        self.opti = None
        self.var_q = None
        self.var_q_last = None
        self.param_tf = None
        self.ee_id = None
        self.init_data = None

    def _import_dependencies(self) -> tuple[Any, Any, Any]:
        if self._casadi is not None and self._pin is not None and self._cpin is not None:
            return self._casadi, self._pin, self._cpin
        _sanitize_sys_path_for_pinocchio()
        import casadi
        import pinocchio as pin
        from pinocchio import casadi as cpin

        self._casadi = casadi
        self._pin = pin
        self._cpin = cpin
        return casadi, pin, cpin

    def build_from_mjcf(self, mjcf_file: str | Path) -> None:
        _, pin, _ = self._import_dependencies()
        self.arm = pin.RobotWrapper.BuildFromMJCF(str(mjcf_file))
        self._create_solver()

    def build_from_urdf(self, urdf_file: str | Path) -> None:
        _, pin, _ = self._import_dependencies()
        self.arm = pin.RobotWrapper.BuildFromURDF(str(urdf_file))
        self._create_solver()

    def _create_solver(self) -> None:
        casadi, pin, cpin = self._import_dependencies()
        if self.arm is None:
            raise RuntimeError("robot model has not been built")

        self.model = self.arm.model
        self.data = self.arm.data
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()

        cq = casadi.SX.sym("q", self.model.nq, 1)
        ctf = casadi.SX.sym("tf", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, cq)
        self.ee_id = self.model.getFrameId(self.frame_name)

        translational_error = casadi.Function(
            "translational_error",
            [cq, ctf],
            [casadi.vertcat(self.cdata.oMf[self.ee_id].translation - ctf[:3, 3])],
        )
        rotational_error = casadi.Function(
            "rotational_error",
            [cq, ctf],
            [casadi.vertcat(cpin.log3(self.cdata.oMf[self.ee_id].rotation @ ctf[:3, :3].T))],
        )

        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.model.nq)
        self.var_q_last = self.opti.parameter(self.model.nq)
        self.param_tf = self.opti.parameter(4, 4)

        translational_cost = casadi.sumsqr(translational_error(self.var_q, self.param_tf))
        rotation_cost = casadi.sumsqr(rotational_error(self.var_q, self.param_tf))
        regularization_cost = casadi.sumsqr(self.var_q)
        smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        self.opti.subject_to(
            self.opti.bounded(self.model.lowerPositionLimit, self.var_q, self.model.upperPositionLimit)
        )
        self.opti.minimize(
            10.0 * translational_cost + 3.0 * rotation_cost + 0.0 * regularization_cost + 0.0 * smooth_cost
        )

        opts = {
            "ipopt": {
                "print_level": 0,
                "max_iter": 500,
                "tol": 1e-5,
            },
            "print_time": False,
            "calc_lam_p": False,
        }
        self.opti.solver("ipopt", opts)
        self.init_data = np.zeros(self.model.nq, dtype=np.float64)

    def solve(self, target_tf, q_init: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict[str, Any]]:
        if self.opti is None or self.model is None or self.data is None or self.ee_id is None:
            raise RuntimeError("solver has not been built")

        pin = self._pin
        assert pin is not None

        tol_pos = 0.005
        target = np.asarray(target_tf, dtype=np.float64).reshape(4, 4)
        if q_init is not None:
            self.init_data = np.asarray(q_init, dtype=np.float64).reshape(self.model.nq)
        assert self.init_data is not None

        self.opti.set_initial(self.var_q, self.init_data)
        self.opti.set_value(self.param_tf, target)
        self.opti.set_value(self.var_q_last, self.init_data)

        try:
            self.opti.solve_limited()
            sol_q = np.asarray(self.opti.value(self.var_q), dtype=np.float64).reshape(self.model.nq)
        except Exception:
            try:
                sol_q = np.asarray(self.opti.debug.value(self.var_q), dtype=np.float64).reshape(self.model.nq)
            except Exception:
                sol_q = np.asarray(self.init_data, dtype=np.float64).reshape(self.model.nq)
            return sol_q.copy(), {
                "q_solution": sol_q.copy(),
                "success": False,
                "pos_error": float("inf"),
                "failure_reason": "solver_exception",
            }

        pin.forwardKinematics(self.model, self.data, sol_q)
        pin.updateFramePlacements(self.model, self.data)
        ee_pose = self.data.oMf[self.ee_id]
        pos_err = float(np.linalg.norm(ee_pose.translation - target[:3, 3]))

        if pos_err > tol_pos:
            return sol_q.copy(), {
                "q_solution": sol_q.copy(),
                "success": False,
                "pos_error": pos_err,
                "failure_reason": "position_tolerance_exceeded",
            }

        self.init_data = sol_q.copy()
        return sol_q.copy(), {
            "q_solution": sol_q.copy(),
            "success": True,
            "pos_error": pos_err,
        }
