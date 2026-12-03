"""Job-script environment: module/locally-built VASP setups and profiles."""

import unittest
from pathlib import Path
from unittest import mock

import yaml

from gogophono.io_menu import config as cfg
from gogophono.io_menu import hpc_scripts as hpc

PACKAGED = Path(cfg.__file__).parent.parent / "workflow_config.yaml"


def _packaged_system(name, profile=""):
    data = yaml.safe_load(PACKAGED.read_text(encoding="utf-8"))
    system = dict(data[name])
    system["profile"] = profile
    return cfg.apply_profile(system, name)


def _script(config, system_name="csf3", **kwargs):
    with mock.patch.object(hpc, "get_config", return_value=config), \
            mock.patch.object(hpc, "get_system_name", return_value=system_name), \
            mock.patch.object(hpc, "say"):
        return hpc.write_job_script("run_opt.py", "job", 42, "04:00:00", 1, **kwargs)


class ApplyProfileTestCase(unittest.TestCase):
    def test_no_profile_leaves_system_unchanged(self):
        system = {"software": {"vasp_std": {"modules": ["a"]}}, "profile": ""}
        self.assertIs(cfg.apply_profile(system), system)

    def test_profile_overlays_only_its_keys(self):
        system = {
            "hpc": {"parallel_environments": "multicore", "qos": ""},
            "software": {
                "vasp_std": {
                    "executable_name": "vasp_std",
                    "executable_cmd": "mpirun -n",
                    "modules": ["vasp/5.4.4"],
                },
            },
            "profile": "local",
            "profiles": {
                "local": {
                    "software": {
                        "vasp_std": {
                            "executable_name": "/opt/vasp/bin/vasp_std",
                            "modules": ["gcc", "openmpi"],
                        }
                    }
                }
            },
        }
        merged = cfg.apply_profile(system)
        vasp = merged["software"]["vasp_std"]
        self.assertEqual(vasp["executable_name"], "/opt/vasp/bin/vasp_std")
        # a list in the profile replaces the system's, not appended to it
        self.assertEqual(vasp["modules"], ["gcc", "openmpi"])
        # keys the profile leaves out are kept
        self.assertEqual(vasp["executable_cmd"], "mpirun -n")
        self.assertEqual(merged["hpc"]["parallel_environments"], "multicore")
        # the system's own settings are not modified in place
        self.assertEqual(system["software"]["vasp_std"]["modules"], ["vasp/5.4.4"])

    def test_unknown_profile_is_an_error(self):
        system = {"profile": "missing", "profiles": {"local": {}}}
        with self.assertRaisesRegex(RuntimeError, "missing"):
            cfg.apply_profile(system, "csf3")

    def test_get_config_applies_the_profile(self):
        configs = {
            "csf3": {
                "software": {"vasp_std": {"executable_name": "vasp_std"}},
                "profile": "local",
                "profiles": {
                    "local": {"software": {"vasp_std": {"executable_name": "/x/vasp"}}}
                },
            }
        }
        with mock.patch.object(cfg, "_config", None), \
                mock.patch.object(cfg, "get_all_configs", return_value=configs), \
                mock.patch.object(cfg, "get_system_name", return_value="csf3"):
            got = cfg.get_config()
        self.assertEqual(got["software"]["vasp_std"]["executable_name"], "/x/vasp")


class JobEnvironmentTestCase(unittest.TestCase):
    def test_module_build_loads_python_then_vasp(self):
        script = _script(_packaged_system("csf3"))
        self.assertIn(
            "module load apps/binapps/anaconda3/2023.03\n"
            "module load apps/intel-19.1/vasp/5.4.4\n",
            script,
        )
        self.assertNotIn("module purge", script)
        self.assertIn("export OMP_NUM_THREADS=1", script)

    def test_local_build_profile_matches_its_hand_written_script(self):
        config = _packaged_system("csf3", "vasp661")
        script = _script(config)
        lines = script.splitlines()
        # purge comes before any load, and every toolchain module is loaded once
        purge = lines.index("module purge")
        loads = [i for i, line in enumerate(lines) if line.startswith("module load")]
        self.assertTrue(loads and purge < min(loads))
        for module in (
            "compilers/gcc/14.2.0",
            "mpi/gcc/openmpi/5.0.7-gcc-14.2.0",
            "libs/gcc/hdf5/1.13.0_mpi5.0.7_gcc14.2.0",
        ):
            self.assertEqual(lines.count(f"module load {module}"), 1)
        self.assertIn("#SBATCH --distribution=block:block", lines)
        self.assertIn(
            "export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:"
            "/mnt/chem01-rds/skelton-group/shared/vasp/amd-fftz/lib:",
            script,
        )
        # the python driver builds its VASP command from these
        vasp = config["software"]["vasp_std"]
        self.assertEqual(vasp["executable_cmd"], "mpirun --bind-to none -n")
        self.assertTrue(vasp["executable_name"].endswith("csf3_bin/vasp_std"))

    def test_path_placeholder_loads_nothing(self):
        script = _script(_packaged_system("GENERIC_SLURM"), "GENERIC_SLURM")
        self.assertNotIn("module load", script)

    def test_exports_replace_thread_defaults(self):
        config = _packaged_system("csf3")
        config["environment"] = {"exports": {"OMP_NUM_THREADS": "4", "FOO": "bar"}}
        script = _script(config)
        self.assertIn("export OMP_NUM_THREADS=4", script)
        self.assertNotIn("export OMP_NUM_THREADS=1", script)
        self.assertIn("export MKL_NUM_THREADS=1", script)
        self.assertIn("export FOO=bar", script)

    def test_extra_directives_sit_before_the_array_line(self):
        config = _packaged_system("csf3")
        config["hpc"] = dict(config["hpc"], extra_directives=["--mem=0"])
        lines = _script(config, array_size=5).splitlines()
        self.assertLess(
            lines.index("#SBATCH --mem=0"), lines.index("#SBATCH --array=1-5")
        )

    def test_sge_uses_the_same_environment(self):
        config = _packaged_system("GENERIC_SGE")
        config["environment"] = {"module_purge": True}
        config["hpc"] = dict(config["hpc"], extra_directives=["-l mem=4G"])
        config["software"] = {"vasp_std": {"modules": ["vasp/6"]}}
        script = _script(config, "GENERIC_SGE")
        self.assertIn("#$ -l mem=4G", script)
        self.assertIn("module purge\n\nmodule load vasp/6", script)


if __name__ == "__main__":
    unittest.main()
