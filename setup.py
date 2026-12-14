from setuptools import setup, find_packages

setup(
    name="gogophono",
    version="0.1.0",
    packages=find_packages(),
    include_package_data=True,
    package_data={
        "gogophono": [
            "workflow_config.yaml",
            "data/*.txt",
            "templates/*.sub",
            "templates/job_scripts/*",
            "templates/python_jobs/*.py",
            "templates/vasp_inputs/*",
        ]
    },
    entry_points={
        "console_scripts": [
            "gogophono=gogophono.main:main",
            "gogophono-cif=gogophono.tools.cif_cli:main",
            "gogophono-zt=gogophono.transport.zt_plot:main",
        ]
    },
    install_requires=[
        "ase",
        "tqdm",
        "pymatgen",
        "numpy",
        "pandas>=1.3.0",
        "matplotlib",
        "prompt_toolkit",
        "importlib_resources",
        "chmpy",
        "openbabel-wheel",
        "art",
        "PyYAML",
        "ruamel.yaml",
        "phonopy",
        "phono3py",
        "seekpath",
    ],
    author="Adam Hill",
    license="MIT",
    description="Workflow tool for setting up phonon calculations with CLI",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/adamrhyshill/gogophono",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)
