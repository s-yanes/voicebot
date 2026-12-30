# Voicebot

Voicebot calls a clinic’s test line and plays a patient. Run the same request twice to compare how the phone agent handles a caller who waits and one who interrupts.

One thing to listen for is whether the final confirmation matches the caller’s choice. In one test, the agent repeated the selected doctor correctly, then named a different doctor twice during confirmation. The recording showed the discrepancy. Only the booking system could show which doctor was actually booked.

## Setup

Use Python 3.10 or newer. In PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python run_calls.py --list
```

Listing scenarios works without credentials and makes no calls.

In `.env`, fill in the LiveKit project URL, API key and secret, and a Deepgram key. Set `TEST_LINE` to a test destination you have permission to call and record. Set `SIP_FROM_NUMBER` to your authorized caller ID. Both numbers need a plus sign, country code and digits only.

Use either a LiveKit outbound trunk ID or the SIP host, username and password. Set `PATIENT_NAME` and `PATIENT_DOB` to a fictional test account. The callback number is optional. The default models use LiveKit Inference. For a model name starting with `claude`, add an Anthropic key.

## Run a test

```powershell
python run_calls.py schedule_new
python run_calls.py schedule_new --persona both
```

The first command makes one call. The second makes two. The control caller waits for the agent to finish. The angry caller tries to interrupt up to three times. Omitting scenario names runs all 16 scenarios, or 32 calls with `--persona both`. Phone and model charges apply.

## Review the result

Each call produces a stereo OGG recording, a text transcript and a JSON file in `calls/`. The clinic is on the left channel and the caller is on the right. Check the audio around an interruption marker to hear whether the speakers actually overlapped.

```powershell
python analyze.py 01 02
```

This sends the selected transcripts to the analysis model and writes suggested findings to `BUG_REPORT.draft.md`. With no call numbers it reviews all eligible transcripts. Keep recordings, transcripts, reports and credentials private.
