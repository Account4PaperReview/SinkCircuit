import os
import json

if os.path.exists("privacy.json"):
    with open("privacy.json", "r") as f:
        privacy = json.load(f)
else:
    raise FileNotFoundError("privacy.json not found")

for key, value in privacy.items():
    os.environ[key] = value

os.chdir(privacy["output_dir"]) 
print("Current working directory: ", os.getcwd()) 