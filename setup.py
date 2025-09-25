from setuptools import setup, find_packages

setup(
    name='phonopy_workflow',
    version='0.1.0',
    packages=find_packages(),
    include_package_data=True,
    package_data={
        "phonopy_workflow": ["templates/*"]
    },
    entry_points={
        'console_scripts': [
            'phonon=phonopy_workflow.main:main'
        ]
    },
    install_requires=[
        'ase',
        'numpy>=1.21.0,<2.0.0',
        'pandas>=1.3.0',
        'matplotlib',
        'prompt_toolkit',
        'importlib_resources',
    ],
    author='Adam Hill',
    description='Workflow tool for setting up phonon calculations with CLI',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/my_package',
    classifiers=[
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.10',
)