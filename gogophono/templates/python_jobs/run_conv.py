# Convergence test driver: VASP single points over a (cutoff, k-mesh) sweep.
#
# The points are planned when the test is set up and listed in
# convergence_points.json (gogophono/convergence/conv_points.py). Submitted as a
# job array, each task runs one point, chosen by its array index; run outside an
# array (no SLURM_ARRAY_TASK_ID / SGE_TASK_ID) it runs every point in turn.
#
#   python run_conv.py [n_cores]
#
# n_cores is the MPI rank count for VASP (absent on systems whose launcher works
# it out, e.g. srun on ARCHER). A point that already has a result is skipped, so
# resubmitting only repeats the points that did not finish. Every point rewrites
# convergence_test.csv from the finished points, in plan order.
import os
import shutil
import sys
import time

from gogophono.convergence import conv_points as cp
from gogophono.io_menu.config import config


def parse_cores(argv):
    """The core count from the command line, or None."""
    for arg in argv[1:]:
        if arg.isdigit():
            return arg
    return None


def vasp_command(build, cores):
    software = config["software"][f"vasp_{build}"]
    parts = [software.get("executable_cmd", ""), cores, software["executable_name"]]
    return " ".join(p for p in parts if p)


CORES = parse_cores(sys.argv)
VASP = {build: vasp_command(build, CORES) for build in ("std", "gam")}


def prepare(point):
    """Write the point's inputs: the test's POSCAR, POTCAR and INCAR plus its
    ENCUT and KPOINTS. Rewritten on every run, so a job script rewritten with
    new resources runs with the INCAR's new NCORE."""
    run = point["dir"]
    os.makedirs(run, exist_ok=True)
    for name in "POSCAR", "POTCAR":
        shutil.copy(name, os.path.join(run, name))
    with open("INCAR", "r") as source:
        incar = source.read()
    with open(os.path.join(run, "INCAR"), "w") as target:
        target.write(incar.rstrip("\n") + "\n")
        target.write("! Added by run_conv.py\n\n")
        target.write("ENCUT = {0:.3f}\n".format(point["cutoff"]))
    n1, n2, n3 = point["kmesh"]
    with open(os.path.join(run, "KPOINTS"), "w") as target:
        target.write("Automatic {0}x{1}x{2}\n0\nGamma\n".format(n1, n2, n3))
        target.write("  {0} {1} {2}\n".format(n1, n2, n3))


def record(point):
    """The point's result, recorded from its run; None if it has not finished.
    A finished run that cannot be read counts as not finished, and says why."""
    try:
        return cp.record_result(".", point)
    except Exception as exc:
        print("{0}: could not read the run ({1}).".format(point["dir"], exc))
        return None


def run_point(point, label):
    """Run one point. Returns True when it has a result."""
    run = point["dir"]
    if cp.point_result(".", point) is not None:
        print("{0} {1}: already finished - skipped.".format(label, run))
        return True
    # a run that finished but was stopped before its result was written
    if record(point) is not None:
        print("{0} {1}: finished earlier - result recorded.".format(label, run))
        cp.write_csv(".")
        return True

    prepare(point)
    command = VASP["gam" if point["kmesh"] == [1, 1, 1] else "std"]
    os.chdir(run)
    # 2>&1: MPI launch errors go to stderr; keep them in the .out file so a
    # failure report quotes the real reason
    os.system('{0} > "../{1}.out" 2>&1'.format(command, run))
    time.sleep(10)
    os.chdir("..")

    result = record(point)
    if result is None:
        # quote the end of VASP's own output: that is where the real reason
        # (e.g. "Tetrahedron method fails for NKPT<4") is printed
        tail = ""
        out_path = "{0}.out".format(run)
        if os.path.isfile(out_path):
            with open(out_path, "r", errors="replace") as reader:
                tail = "".join(reader.readlines()[-15:])
        print(
            "Error: job failed - VASP run {0} did not finish (no complete "
            "OUTCAR). Last lines of {1}:\n{2}".format(run, out_path, tail)
        )
        return False

    cp.write_csv(".")
    print("{0} {1}: completed in {2:.2f} s".format(label, run, result["t [s]"]))
    return True


if __name__ == "__main__":
    for name in "INCAR", "POSCAR", "POTCAR":
        if not os.path.isfile(name):
            print("Error: job failed - required file '{0}' not found.".format(name))
            sys.exit(1)
    points = cp.read_plan(".")
    if not points:
        print(
            "Error: job failed - no {0} here. Set the convergence test up "
            "again.".format(cp.PLAN_NAME)
        )
        sys.exit(1)
    total = len(points)

    task_id = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SGE_TASK_ID")
    if task_id is not None and task_id.isdigit():
        index = int(task_id)
        point = next((p for p in points if p["index"] == index), None)
        if point is None:
            print(
                "Error: job failed - array task {0} is not one of the {1} "
                "points.".format(index, total)
            )
            sys.exit(1)
        sys.exit(0 if run_point(point, "[{0}/{1}]".format(index, total)) else 1)

    # not an array task: every point in turn. The points are independent, so a
    # failed one does not stop the rest.
    failed = [
        p["dir"]
        for p in points
        if not run_point(p, "[{0}/{1}]".format(p["index"], total))
    ]
    if failed:
        print(
            "Error: job failed - {0} of {1} points did not finish: {2}".format(
                len(failed), total, ", ".join(failed)
            )
        )
        sys.exit(1)
    print("All {0} convergence points complete.".format(total))
    sys.exit(0)
