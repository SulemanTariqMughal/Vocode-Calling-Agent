# PatientLinkAI – Voice Agent (Quick Start)


1) Clone the repository
git clone https://git.stella-apps.com/stella/Stella-PatientLinkAI.git
cd Stella-PatientLinkAI


2) Create and activate a virtual environment
python -m venv venv
.venv\Scripts\Activate.ps1
Python version: 3.11.5


3) Install dependencies
pip install -r requirements.txt


4) Commands to run the project
Start the FastAPI server:
```bash
uvicorn quick_call_server:app --host 0.0.0.0 --port 8000

In another terminal, deactivate the venv, and run:
ngrok http 8000 OR ngrok http --region=ap --log=stdout 8000 (if ngrok doesn't show forwarding logs).


Open the live monitor UI in a browser:
```
http://localhost:8000/static/demo.html
```
