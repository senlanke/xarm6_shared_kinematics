from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent


def default_xarm6_mjcf_path() -> Path:
    return (REPO_ROOT / "improved_rrt_robot" / "assets" / "ufactory_xarm6" / "xarm6.xml").resolve()


def default_xarm6_urdf_path() -> Path:
    return (REPO_ROOT / "xarm6_workspace" / "models" / "ufactory_xarm6" / "xarm6_robot.urdf").resolve()
