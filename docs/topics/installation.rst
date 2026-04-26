Installation
-------------

Installating Dependencies (UNIX)
================================

We assume that Python 3.10+ is installed on your system, and you have Poetry installed for dependency management.

Set Up Virtual Environment
--------------------------

1. Navigate to the project directory:

   .. code-block:: bash

      cd galaxyHackers

Installing Dependencies
-----------------------

Option 1: using Poetry 2.0.0+
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Enter the Poetry environment:

   .. code-block:: bash

      poetry env activate

2. Install the project dependencies:

   .. code-block:: bash

      poetry install

Option 2: using pip
^^^^^^^^^^^^^^^^^^^

If Poetry doesn't suit your needs or it fails to fetch all required libraries, you can use pip to install all dependencies.

1. (Optional) Set up and activate the virtual environment:

   .. code-block:: bash

      python3.10 -m venv venv
      source ./venv/bin/activate

2. Install the necessary packages using pip:

   .. code-block:: bash

      pip install torch torchvision timm torch_optimizer tqdm
      pip install numpy pandas matplotlib scikit-learn Pillow
      pip install astropy astroquery pixell dynaconf wget
      pip install comet_ml h5py ultralytics
