import requests
import json
import time
import os
import shutil
import logging
from dotenv import load_dotenv

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration — loaded from .env
USER_ID = os.environ["RUNCOMFY_USER_ID"]
API_TOKEN = os.environ["RUNCOMFY_API_TOKEN"]
WORKFLOW_VERSION_ID = os.environ["RUNCOMFY_WORKFLOW_VERSION_ID"]
SERVER_TYPE = "medium"
FALLBACK_SERVER_TYPE = "medium"
ESTIMATED_DURATION = 3600  # 12 minutes
HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

# Global variables to track machine state
current_server_id = None
current_comfy_url = None
last_activity_time = None
TIMEOUT_SECONDS = 4200  # 10 minutes timeout for machine
MAX_RETRIES = 3  # Number of retries for calls
RETRY_DELAY = 5  # Seconds between retries

# Updated workflow JSON for CatVTON
WORKFLOW_JSON = {
    "10": {
        "inputs": {
            "image": "RunComfy_examples_1152_1.png",
            "upload": "image"
        },
        "class_type": "LoadImage",
        "_meta": {"title": "Target Person"}
    },
    "11": {
        "inputs": {
            "image": "RunComfy_examples_1152_2.png",
            "upload": "image"
        },
        "class_type": "LoadImage",
        "_meta": {"title": "Reference Garment"}
    },
    "12": {
        "inputs": {
            "catvton_path": "zhengchong/CatVTON"
        },
        "class_type": "LoadAutoMasker",
        "_meta": {"title": "Load AutoMask Generator"}
    },
    "13": {
        "inputs": {
            "cloth_type": "upper",
            "pipe": ["12", 0],
            "target_image": ["10", 0]
        },
        "class_type": "AutoMasker",
        "_meta": {"title": "Auto Mask Generation"}
    },
    "14": {
        "inputs": {
            "images": ["13", 1]
        },
        "class_type": "PreviewImage",
        "_meta": {"title": "Masked Target"}
    },
    "15": {
        "inputs": {
            "images": ["13", 0]
        },
        "class_type": "PreviewImage",
        "_meta": {"title": "Binary Mask"}
    },
    "16": {
        "inputs": {
            "seed": 505824879015184,
            "steps": 50,
            "cfg": 2.5,
            "pipe": ["17", 0],
            "target_image": ["10", 0],
            "refer_image": ["11", 0],
            "mask_image": ["13", 0]
        },
        "class_type": "CatVTON",
        "_meta": {"title": "TryOn by CatVTON"}
    },
    "17": {
        "inputs": {
            "sd15_inpaint_path": "runwayml/stable-diffusion-inpainting",
            "catvton_path": "zhengchong/CatVTON",
            "mixed_precision": "bf16"
        },
        "class_type": "LoadCatVTONPipeline",
        "_meta": {"title": "Load CatVTON Pipeline"}
    },
    "24": {
        "inputs": {
            "filename_prefix": "1152",
            "images": ["16", 0]
        },
        "class_type": "SaveImage",
        "_meta": {"title": "Save Image"}
    }
}

# Step 0: Validate the user ID and token
def validate_user_and_token():
    url = f"https://beta-api.runcomfy.net/prod/api/users/{USER_ID}/workflows"
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, headers=HEADERS)
            response.raise_for_status()
            workflows = response.json()
            logger.info("User ID and token validated successfully. Workflows retrieved:")
            for workflow in workflows:
                version_id = workflow.get("version_id")
                workflow_id = workflow.get("id")
                name = workflow.get("name", "Unnamed Workflow")
                logger.info(f" - Workflow: {name}, Version ID: {version_id}, Numeric ID: {workflow_id}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Attempt {attempt + 1}/{MAX_RETRIES} failed validating user and token: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                return False

# Step 1: Check for existing machine or launch a new one
def get_or_launch_machine(user_id):
    global current_server_id, current_comfy_url, last_activity_time
    if current_server_id and current_comfy_url:
        url = f"https://beta-api.runcomfy.net/prod/api/users/{user_id}/servers/{current_server_id}"
        for attempt in range(MAX_RETRIES):
            try:
                response = requests.get(url, headers=HEADERS)
                response.raise_for_status()
                status = response.json()
                logger.debug(f"Machine status response: {status}")
                if "current_status" in status and status["current_status"] == "Ready":
                    logger.info(f"Reusing existing machine: {current_server_id}")
                    last_activity_time = time.time()
                    return current_server_id, current_comfy_url
                else:
                    logger.info(f"Existing machine {current_server_id} is not ready: {status.get('current_status', 'Unknown')}")
                    current_server_id = None
                    current_comfy_url = None
                    break
            except requests.exceptions.RequestException as e:
                logger.error(f"Attempt {attempt + 1}/{MAX_RETRIES} failed checking existing machine status: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                else:
                    current_server_id = None
                    current_comfy_url = None
                    break

    url = f"https://beta-api.runcomfy.net/prod/api/users/{user_id}/servers"
    payloads = [
        {"workflow_version_id": WORKFLOW_VERSION_ID, "server_type": SERVER_TYPE, "estimated_duration": ESTIMATED_DURATION},
        {"workflow_version_id": WORKFLOW_VERSION_ID, "server_type": FALLBACK_SERVER_TYPE, "estimated_duration": ESTIMATED_DURATION}
    ]
    
    for i, payload in enumerate(payloads):
        for attempt in range(MAX_RETRIES):
            try:
                logger.info(f"Attempt {attempt + 1}/{MAX_RETRIES} of payload {i + 1}: Launching machine with payload: {payload}")
                response = requests.post(url, headers=HEADERS, json=payload)
                response.raise_for_status()
                response_json = response.json()
                logger.info(f"Launch Machine Response: {response_json}")
                current_server_id = response_json["server_id"]
                last_activity_time = time.time()
                current_comfy_url = wait_for_machine(user_id, current_server_id)
                return current_server_id, current_comfy_url
            except requests.exceptions.RequestException as e:
                logger.error(f"Attempt {attempt + 1}/{MAX_RETRIES} of payload {i + 1} failed: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                elif i == len(payloads) - 1 and attempt == MAX_RETRIES - 1:
                    raise Exception("All attempts to launch machine failed.")

# Step 2: Wait for machine to be ready
def wait_for_machine(user_id, server_id):
    url = f"https://beta-api.runcomfy.net/prod/api/users/{user_id}/servers/{server_id}"
    while True:
        for attempt in range(MAX_RETRIES):
            try:
                response = requests.get(url, headers=HEADERS)
                response.raise_for_status()
                status = response.json()
                logger.debug(f"Machine status response: {status}")
                if "current_status" not in status:
                    raise KeyError(f"'current_status' not found in API response: {status}")
                if status["current_status"] == "Ready":
                    logger.info(f"Machine {server_id} is ready")
                    return status["main_service_url"]
                logger.info(f"Machine status: {status['current_status']}")
                time.sleep(5)
                break
            except (requests.exceptions.RequestException, KeyError) as e:
                logger.error(f"Attempt {attempt + 1}/{MAX_RETRIES} failed checking machine status: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                else:
                    raise Exception(f"Failed to check machine status after {MAX_RETRIES} attempts: {e}")
        time.sleep(5)

# Step 3: Upload images
def upload_images(comfy_url, person_image_path, garment_image_path):
    files = {"image": open(person_image_path, "rb")}
    response = requests.post(f"{comfy_url}/upload/image", files=files, data={"type": "input", "overwrite": "true"})
    response.raise_for_status()
    person_filename = response.json()["name"]
    logger.info(f"Uploaded person image as: {person_filename}")

    files = {"image": open(garment_image_path, "rb")}
    response = requests.post(f"{comfy_url}/upload/image", files=files, data={"type": "input", "overwrite": "true"})
    response.raise_for_status()
    garment_filename = response.json()["name"]
    logger.info(f"Uploaded garment image as: {garment_filename}")

    return person_filename, garment_filename

# Step 4: Queue the workflow with modified inputs
def modify_and_queue_workflow(comfy_url, person_filename, garment_filename, cloth_type):
    workflow = WORKFLOW_JSON.copy()
    
    workflow["10"]["inputs"]["image"] = person_filename
    workflow["11"]["inputs"]["image"] = garment_filename
    workflow["13"]["inputs"]["cloth_type"] = cloth_type
    
    prompt_payload = {
        "prompt": workflow,
        "client_id": "python-script-client"
    }
    
    url = f"{comfy_url}/prompt"
    response = requests.post(url, headers={"Content-Type": "application/json"}, json=prompt_payload)
    response.raise_for_status()
    response_json = response.json()
    logger.info(f"Prompt queued successfully. Response: {response_json}")
    return response_json["prompt_id"]

# Step 5: Retrieve outputs
def get_outputs(comfy_url, prompt_id):
    url = f"{comfy_url}/history/{prompt_id}"
    while True:
        response = requests.get(url)
        response.raise_for_status()
        history = response.json()
        if prompt_id in history:
            outputs = history[prompt_id]["outputs"]
            logger.info(f"Workflow outputs: {outputs}")
            output_images = []
            if "24" in outputs and "images" in outputs["24"]:
                for item in outputs["24"]["images"]:
                    if item["filename"].startswith("1152"):
                        output_path = download_file(comfy_url, item["filename"], item["type"])
                        output_images.append(output_path)
            if not output_images:
                logger.warning("No final try-on image found in outputs")
            return output_images
        logger.info("Waiting for workflow to complete...")
        time.sleep(2)

# Step 6: Download output files
def download_file(comfy_url, filename, file_type="output"):
    url = f"{comfy_url}/view?filename={filename}&type={file_type}"
    response = requests.get(url)
    response.raise_for_status()
    output_path = os.path.join("static", "outputs", filename).replace("\\", "/")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(response.content)
    logger.info(f"Downloaded: {output_path}")
    return output_path

# Step 7: Stop the machine
def stop_machine(user_id, server_id):
    global current_server_id, current_comfy_url
    url = f"https://beta-api.runcomfy.net/prod/api/users/{user_id}/servers/{server_id}"
    try:
        response = requests.delete(url, headers=HEADERS)
        response.raise_for_status()
        logger.info(f"Machine {server_id} stopped.")
        if current_server_id == server_id:
            current_server_id = None
            current_comfy_url = None
    except requests.exceptions.RequestException as e:
        logger.error(f"Error stopping machine {server_id}: {e}")

# Main function to run the workflow
def run_workflow(person_image_path, garment_image_path, cloth_type):
    global last_activity_time
    if cloth_type not in ["upper", "lower"]:
        raise ValueError("cloth_type must be either 'upper' or 'lower'")
    
    try:
        if not validate_user_and_token():
            raise Exception("Failed to validate credentials")

        if last_activity_time and (time.time() - last_activity_time) > TIMEOUT_SECONDS:
            if current_server_id:
                logger.info(f"Timeout reached. Stopping machine {current_server_id}")
                stop_machine(USER_ID, current_server_id)

        server_id, comfy_url = get_or_launch_machine(USER_ID)
        logger.info(f"Using server ID: {server_id}, ComfyUI URL: {comfy_url}")

        person_filename, garment_filename = upload_images(comfy_url, person_image_path, garment_image_path)
        prompt_id = modify_and_queue_workflow(comfy_url, person_filename, garment_filename, cloth_type)
        logger.info(f"Prompt ID: {prompt_id}")
        output_images = get_outputs(comfy_url, prompt_id)
        last_activity_time = time.time()

        relative_output_images = [os.path.join("static", "outputs", os.path.basename(path)).replace("\\", "/") for path in output_images]
        logger.info(f"Returning output images: {relative_output_images}")
        return relative_output_images
    except Exception as e:
        logger.error(f"Error: {e}")
        raise