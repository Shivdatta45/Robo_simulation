
import re
import json


VALID_PLACES = [
    "home",
    "living_room",
    "kitchen",
    "bedroom"
]


def parse_single_command(text):

    text = text.lower().strip()

    # Navigation
    for place in VALID_PLACES:

        place_words = place.replace("_", " ")

        patterns = [
            rf"\bgo to (?:the )?{re.escape(place_words)}\b",
            rf"\bmove to (?:the )?{re.escape(place_words)}\b",
            rf"\bnavigate to (?:the )?{re.escape(place_words)}\b",
            rf"\bvisit (?:the )?{re.escape(place_words)}\b"
        ]

        if any(re.search(p, text) for p in patterns):
            return {
                "action": "navigate_to",
                "place": place
            }

    # Return home
    if any(phrase in text for phrase in [
        "return home",
        "go home",
        "come back home"
    ]):
        return {
            "action": "return_home"
        }

    # Wait
    wait_match = re.search(
        r"\bwait(?: for)?\s+(\d+)\s+seconds?\b",
        text
    )

    if wait_match:

        seconds = int(wait_match.group(1))

        if 1 <= seconds <= 300:
            return {
                "action": "wait",
                "seconds": seconds
            }

        return {
            "error": "Wait duration must be between 1 and 300 seconds."
        }

    # Report
    if any(phrase in text for phrase in [
        "report status",
        "give me a report",
        "what is your status"
    ]):
        return {
            "action": "report",
            "text": "Please report the robot's current status."
        }

    return {
        "error": "Command not understood: " + text
    }


def parse_command(command):

    text = command.lower().strip()

    if not text:
        return {
            "error": "Empty command. Please enter an instruction."
        }

    # Split commands connected by 'and' or 'and then'
    parts = re.split(
        r"\s+and(?:\s+then)?\s+",
        text
    )

    actions = []

    for part in parts:

        result = parse_single_command(part)

        if "error" in result:
            return {
                "error": result["error"]
            }

        actions.append(result)

    return {
        "actions": actions
    }


def main():

    print("Natural Language Task Parser")
    print("Type 'exit' to stop.")

    while True:

        command = input("\nEnter robot command: ")

        if command.lower().strip() == "exit":
            break

        result = parse_command(command)

        print("\nGenerated JSON:")
        print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()

