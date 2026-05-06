from setuptools import setup
import os
from glob import glob

package_name = 'tech_detection_node'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Modeller 
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='melike',
    maintainer_email='melike@todo.todo',
    description='Duba Tespit Projesi',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
    'tech_detection_node = tech_detection_node.tech_detection_node:main',
    'video_pub = tech_detection_node.video_publisher:main',
],
    },
)