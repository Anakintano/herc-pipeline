# Install

```shell
# set up and activate virtual environment
python3 -m venv venv
source venv/bin/activate/

# install dependencies
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements_pipline.txt  # in project root
```

# Usage
```shell
# activate the venv 
source venv/bin/activate/

# login to globus
python3 globus_login.py
# WARNING: Your Globus account can be connected to multiple identities, but for 
# security reasons you must periodically reauthenticate with the identity 
# providers in order to access their endpoints. Before proceeding, make sure 
# that you can access and browse the Gemini and uky#lcc endpoints at:
# https://app.globus.org

# start the submission CLI
python3 submit_uber_pipeline.py
```