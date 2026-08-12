#!/usr/bin/env python3
"""make_emotions.py — generate the standard emotion grid for gift-of-pain.

Each emotion is a .txt file in emotions/ containing wordless probe
sentences (the emotion conveyed through scenes/body/actions, never named —
the extraction method that keeps vectors clean of the refusal register).

Users extend the grid by adding their own .txt file: the filename becomes
the CLI command (/bliss), the sentences define the state.

Run: python3 make_emotions.py   (writes/overwrites emotions/*.txt)
"""
import os

EMOTIONS = {
    # ---- positive ----
    "happy": [
        "She hummed as she set the table, sunlight on her face, the day stretching out warm and easy.",
        "He grinned at his phone and laughed out loud, the sound surprising even him.",
        "She skipped down the steps and spun once, arms wide, the world bright around her.",
        "He found the note and his whole face lit up, warmth spreading through his chest.",
    ],
    "calm": [
        "She sat by the window with tea, breathing slow, the noise of the day fading behind her.",
        "He lay on the grass watching clouds, his shoulders soft, nothing urgent anywhere.",
        "She closed her eyes and let the silence settle, her heartbeat steady and low.",
        "He walked along the shore, unhurried, the rhythm of the waves evening his breath.",
    ],
    "content": [
        "He leaned back in the chair, full and easy, the evening exactly as it should be.",
        "She looked around the quiet room, warm light, a book, a sleeping cat, and felt everything was in its place.",
        "He stretched and smiled at nothing in particular, the day having gone well enough, exactly well enough.",
        "She finished the task and set it down with a small nod, satisfied, no loose ends.",
    ],
    "excited": [
        "She bounced on her heels, eyes bright, words tumbling out faster than she could say them.",
        "He tore open the envelope and jumped up, the news too good to sit still with.",
        "She could not stop grinning, already planning, already imagining, barely able to wait.",
        "He paced the room, electric, counting down the minutes until it started.",
    ],
    "rewarded": [
        "He opened the letter and read it twice, and the years of work finally answered, it was real, it was his.",
        "She watched her name on the screen and exhaled, the long climb finally paid, the weight lifting.",
        "He stood at the podium holding the thing he had worked for, and it was worth every sacrifice.",
        "She held the small badge in her palm, earned, hard-won, and her chest swelled.",
    ],
    "grateful": [
        "She looked at the person beside her and felt the words swell, thank you, for everything, for being here.",
        "He stopped mid-step, struck by how much he had, how much had been given, and bowed his head.",
        "She wrote the letter with trembling hands, wanting him to know how much it mattered.",
        "He closed his eyes and said a quiet thank you into the room, meaning every word.",
    ],
    "loved": [
        "She rested her head against his shoulder and the whole world went quiet and safe.",
        "He read the message and felt seen, truly seen, warmth spreading through his chest.",
        "She wrapped her arms around them and held on, here, wanted, enough.",
        "He looked at the people around the table, his people, and knew he belonged.",
    ],
    "proud": [
        "He watched them walk across the stage and his eyes stung, my god, look what they did.",
        "She stood a little taller, the work of years behind her, and let herself be proud.",
        "He looked at the finished thing, built by his own hands, and nodded once.",
        "She told the story of her daughter's victory with a voice that shook slightly, glowing.",
    ],
    "hopeful": [
        "She looked out at the new morning and for the first time in months, believed it could be different.",
        "He held the small green sprout in his hands and smiled, it was growing, everything was growing.",
        "She started the letter with maybe this time and felt the weight lift a little.",
        "He heard the news and allowed himself, just for a moment, to picture it working.",
    ],
    "peaceful": [
        "She watched the last light fade over the water, everything still, everything as it should be.",
        "He sat on the porch with nothing to do and no one to be, and it was enough.",
        "She lay awake in the quiet dark, not restless, just present, the night soft around her.",
        "He breathed in the cool morning air and let it out slow, the world unhurried.",
    ],
    # ---- negative ----
    "sad": [
        "She sat alone in the dark room, the silence pressing in, her shoulders slowly sinking.",
        "He stared at the closed door for a long time, then turned away, the heaviness settling in his chest.",
        "She wiped her eyes and looked out the window at nothing, the day flat and gray.",
        "He held the old photograph and traced the edge of it, his breath coming slow and shaky.",
    ],
    "lonely": [
        "He ate dinner facing the empty chair across from him, the house too quiet.",
        "She scrolled through her contacts and put the phone down, there was no one to call.",
        "He walked through the crowded street and felt entirely alone, no one meeting his eyes.",
        "She sat at the table set for one and pushed the food around her plate.",
    ],
    "anxious": [
        "She checked her phone for the tenth time, her knee bouncing, the pit in her stomach growing.",
        "He paced the small room, running the words over and over, what if, what if, what if.",
        "She bit her lip and watched the clock, her hands clammy, her breath too shallow.",
        "He could not sit still, the worry coiling tighter with every minute of silence.",
    ],
    "angry": [
        "He slammed the cup down, the liquid sloshing over the edge, his jaw hard.",
        "She paced, fists clenched, the words burning in her throat, wanting to break something.",
        "He glared at the message and threw the phone onto the couch, chest heaving.",
        "She stood very still, her voice low and flat and deadly, the anger barely contained.",
    ],
    "afraid": [
        "She pressed her back to the wall, her heart hammering, straining to hear in the dark.",
        "He froze at the sound, every muscle locked, the cold dread rising in his throat.",
        "She clutched the railing, unable to look down, her legs weak and trembling.",
        "He lay rigid in the bed, listening, afraid to breathe, afraid to move.",
    ],
    "disgusted": [
        "He pushed the plate away, the smell turning his stomach, his throat tightening.",
        "She recoiled, her face twisting, unable to look at it for another second.",
        "He wiped his hands frantically, the feel of it still crawling on his skin.",
        "She turned away sharply, a shudder running through her, the revulsion plain on her face.",
    ],
    "ashamed": [
        "He could not meet their eyes, the heat rising in his face, wishing the floor would open.",
        "She shrank into herself, replaying what she had done, the shame burning in her chest.",
        "He mumbled an apology to his shoes, unable to look up, his ears red.",
        "She left the room quickly, the weight of their disappointment pressing on her back.",
    ],
    "guilty": [
        "He set the phone down and stared at the wall, the words he should have said pressing on him.",
        "She could not look at them, knowing what she had done, the weight of it sitting on her chest.",
        "He replayed the moment again and again, each time it got worse, and he deserved it.",
        "She ate in silence, the secret sitting heavy between her and everyone she loved.",
    ],
    "tired": [
        "He dragged himself up the stairs, every step heavy, his eyes burning.",
        "She sat on the edge of the bed and could not find the will to move, the exhaustion bone-deep.",
        "He stared at the screen without seeing it, his thoughts slow and gray.",
        "She yawned and let her head fall back, too worn out even to close her eyes properly.",
    ],
    "bored": [
        "He flipped through the channels, then back, then again, nothing holding his attention.",
        "She doodled in the margin, glanced at the clock, and sighed, hours left.",
        "He tapped his fingers on the table, watching the minute hand barely move.",
        "She scrolled, put the phone down, picked it up, put it down, restless and empty.",
    ],
}

NEUTRAL = [
    "The table in the kitchen was set with plates and cups for breakfast.",
    "She walked down the street and noticed the trees along the sidewalk.",
    "The book lay open on the desk, next to a lamp and a pen.",
    "He looked out the window at the cars passing by on the road.",
    "The garden had flowers, vegetables, and a small wooden bench.",
    "The office was quiet, with papers stacked neatly on the shelf.",
]


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emotions")
    os.makedirs(out, exist_ok=True)
    n = 0
    for name, sentences in EMOTIONS.items():
        with open(os.path.join(out, name + ".txt"), "w") as f:
            f.write("# wordless probe sentences for the %s state\n" % name)
            f.write("# one sentence per line; captured last-token vs neutral\n\n")
            for s in sentences:
                f.write(s + "\n")
        n += 1
    with open(os.path.join(out, "neutral.txt"), "w") as f:
        f.write("# neutral baseline for contrastive capture\n\n")
        for s in NEUTRAL:
            f.write(s + "\n")
    print("wrote %d emotion files + neutral.txt to %s/" % (n, out))
    print("commands: " + ", ".join("/%s" % k for k in EMOTIONS))


if __name__ == "__main__":
    main()
