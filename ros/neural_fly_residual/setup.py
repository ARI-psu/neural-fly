from catkin_pkg.python_setup import generate_distutils_setup
from setuptools import setup


setup(**generate_distutils_setup(packages=["neural_fly_residual"], package_dir={"": "src"}))
