from glob import glob

from setuptools import find_packages, setup

package_name = "ch_inference_test"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="yl",
    maintainer_email="yl@example.com",
    description="Inference task runner for AIC policy evaluation without aic_engine.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "ch_inference_test_runner = ch_inference_test.nodes.task_runner:main",
        ],
    },
)
