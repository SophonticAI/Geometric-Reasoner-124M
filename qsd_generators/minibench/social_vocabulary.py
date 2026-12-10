"""Vocabulary system for SocialBench Mini.

Provides emotional states, cue pools, response patterns, and scenario families.
All randomisation uses the provided RNG for reproducibility.
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Character names and settings
# ---------------------------------------------------------------------------

CHARACTER_NAMES = [
    "Alex", "Jordan", "Sam", "Riley", "Morgan",
    "Casey", "Quinn", "Drew", "Taylor", "Avery",
]

SETTINGS = [
    "studio", "office", "kitchen", "park",
    "classroom", "workshop", "garden", "café",
    "living room", "hallway", "library", "porch",
]

# ---------------------------------------------------------------------------
# Emotional states with cue pools
# ---------------------------------------------------------------------------
# Each cue uses {name} as placeholder for the character name.
# Valence determines which response tags rank highest.

EMOTIONAL_STATES = {
    # --- Vulnerable ---
    "nervous": {
        "valence": "vulnerable",
        "label": "nervous",
        "cues": [
            "{name}'s hands are trembling",
            "{name} won't make eye contact",
            "{name}'s voice is shaky",
            "{name} keeps glancing at the door",
            "{name} is fidgeting with their sleeve",
            "{name} is biting their lip",
            "{name} is speaking very quietly",
            "{name} is wringing their hands",
            "{name} keeps shifting their weight from foot to foot",
            "{name}'s voice keeps breaking",
            "{name} is picking at their nails",
            "{name} keeps swallowing hard",
        ],
    },
    "sad": {
        "valence": "vulnerable",
        "label": "sad",
        "cues": [
            "{name} is speaking very quietly",
            "{name} is staring at the ground",
            "{name} keeps pausing between words",
            "{name}'s shoulders are slumped",
            "{name}'s eyes are red",
            "{name} keeps trailing off mid-sentence",
            "{name}'s voice sounds hollow and flat",
            "{name} is moving very slowly",
            "{name}'s arms are hanging limply at their sides",
            "{name} is barely nodding",
            "{name} seems far away",
        ],
    },
    "ashamed": {
        "valence": "vulnerable",
        "label": "ashamed",
        "cues": [
            "{name} is staring at the floor",
            "{name} keeps saying 'sorry'",
            "{name}'s voice is barely audible",
            "{name} is hunched over",
            "{name} flinches when you look at them",
            "{name} is covering their face with their hands",
            "{name}'s shoulders are curled inward",
            "{name} won't lift their gaze",
            "{name} is making themselves as small as possible",
            "{name} keeps apologizing over and over",
            "{name} turns away when you lean in",
        ],
    },
    # --- Positive ---
    "excited": {
        "valence": "positive",
        "label": "excited",
        "cues": [
            "{name} is grinning widely",
            "{name} is bouncing on their heels",
            "{name} is speaking quickly",
            "{name} keeps making direct eye contact",
            "{name} is gesturing broadly",
            "{name}'s voice is rising with enthusiasm",
            "{name} is leaning forward eagerly",
            "{name} is beaming",
            "{name} is rocking forward on their toes",
            "{name} is practically glowing",
            "{name} keeps clapping their hands together",
            "{name}'s eyes are sparkling",
            "{name} is talking over themselves",
        ],
    },
    "proud": {
        "valence": "positive",
        "label": "proud",
        "cues": [
            "{name} is standing tall",
            "{name} can't stop smiling",
            "{name} keeps gesturing toward what they made",
            "{name}'s voice is steady and warm",
            "{name} is making eye contact with everyone",
            "{name}'s chin is lifted",
            "{name}'s shoulders are back and relaxed",
            "{name} is speaking with quiet confidence",
            "{name} keeps nodding to themselves",
            "{name} takes a deep satisfied breath",
            "{name} is pointing things out eagerly",
        ],
    },
    "hopeful": {
        "valence": "positive",
        "label": "hopeful",
        "cues": [
            "{name} is leaning forward with wide eyes",
            "{name}'s voice has a tentative brightness",
            "{name} is searching your face for a reaction",
            "{name} is smiling but biting their lip",
            "{name} is clasping their hands together",
            "{name}'s voice lifts at the end of every sentence",
            "{name} keeps glancing at you expectantly",
            "{name} is sitting up straighter",
            "{name} is nodding slowly as they speak",
            "{name} has a cautious smile spreading across their face",
        ],
    },
    # --- Negative ---
    "angry": {
        "valence": "negative",
        "label": "angry",
        "cues": [
            "{name}'s jaw is clenched",
            "{name} is speaking through gritted teeth",
            "{name}'s arms are crossed tightly",
            "{name} is pacing back and forth",
            "{name}'s voice is rising",
            "{name}'s nostrils are flaring",
            "{name}'s hands are balled into fists",
            "{name} is glaring",
            "{name}'s voice is tight and clipped",
            "{name} is standing rigid",
            "{name} keeps jabbing the air with their finger",
        ],
    },
    "frustrated": {
        "valence": "negative",
        "label": "frustrated",
        "cues": [
            "{name} keeps sighing heavily",
            "{name} runs their hands through their hair",
            "{name} is speaking in short, clipped sentences",
            "{name} keeps shaking their head",
            "{name}'s voice has a tight, strained quality",
            "{name} is rubbing their temples",
            "{name} keeps throwing their hands up",
            "{name} is muttering under their breath",
            "{name} keeps pushing things aside",
            "{name} is closing their eyes and exhaling sharply",
            "{name} is drumming their fingers on the table",
        ],
    },
}

# ---------------------------------------------------------------------------
# Linguistic cues — speech patterns instead of body language
# ---------------------------------------------------------------------------
# Same structure as EMOTIONAL_STATES. The model reads actual language
# rather than descriptions of physical states it has never perceived.
# Each cue is a speech act or described language pattern.

LINGUISTIC_CUES = {
    "nervous": {
        "valence": "vulnerable",
        "label": "nervous",
        "cues": [
            '{name} says "I\'m sorry, is this okay? I wasn\'t sure if I should..."',
            '{name} keeps starting sentences and then stopping halfway through',
            '{name} says "Never mind, forget I said anything" but then keeps talking',
            '{name} asks "Are you sure it\'s okay?" three times in a row',
            '{name} says "I don\'t know, maybe this was a bad idea"',
            '{name} keeps adding "if that\'s alright" to the end of every sentence',
            '{name} says "Sorry, sorry" before every question they ask',
            '{name} says "You probably don\'t want to hear about this, but..."',
            '{name} keeps asking "Is this too much? Tell me if this is too much"',
            '{name} trails off with "I just... I don\'t know... it\'s probably nothing"',
            '{name} says "I\'m overthinking this, aren\'t I?"',
        ],
    },
    "sad": {
        "valence": "vulnerable",
        "label": "sad",
        "cues": [
            '{name} says "It doesn\'t matter" in a way that clearly means it does',
            '{name} keeps giving one-word answers',
            '{name} says "I\'m fine" without any conviction',
            '{name} says "I just... yeah" and doesn\'t finish the thought',
            '{name} says "Can we talk about something else?" very quietly',
            '{name} keeps saying "I don\'t know" to every question',
            '{name} says "Sorry, what were you saying?" like they weren\'t really listening',
            '{name} says "It is what it is" with a long pause afterward',
            '{name} answers "Sure" flatly when asked how things are going',
            '{name} says "I\'m tired" in a way that seems to mean more than sleep',
        ],
    },
    "ashamed": {
        "valence": "vulnerable",
        "label": "ashamed",
        "cues": [
            '{name} says "I know, I know, I messed it up"',
            '{name} says "You don\'t have to pretend it\'s okay"',
            '{name} says "I\'m sorry, this is embarrassing" and tries to change the subject',
            '{name} says "Please don\'t look at it too closely"',
            '{name} says "I should have done better, I know"',
            '{name} says "Forget it. It\'s stupid. I shouldn\'t have shown you"',
            '{name} says "I\'m sorry" before anyone has said anything critical',
            '{name} says "You probably think I\'m an idiot"',
            '{name} keeps deflecting with "It\'s not a big deal, honestly"',
            '{name} says "I don\'t know why I brought this up"',
            '{name} says "Just... don\'t tell anyone, okay?"',
        ],
    },
    "excited": {
        "valence": "positive",
        "label": "excited",
        "cues": [
            '{name} says "Oh my god, you have to see this!"',
            '{name} says "Wait wait wait, before you say anything, let me show you the best part"',
            '{name} says "I finished it! I think you\'re going to love what I did"',
            '{name} keeps jumping between topics because they want to tell you everything at once',
            '{name} says "Okay so listen, this is going to sound amazing"',
            '{name} says "I\'ve been dying to show someone — look!"',
            '{name} says "You\'re not going to believe this" and can barely get the words out',
            '{name} says "This changes everything, right? Tell me this changes everything"',
            '{name} keeps interrupting themselves with "Oh! And another thing!"',
            '{name} says "I can\'t even explain it, just look, just look!"',
            '{name} says "So I had this idea and I just went for it and it actually worked!"',
        ],
    },
    "proud": {
        "valence": "positive",
        "label": "proud",
        "cues": [
            '{name} says "I worked really hard on this and I\'m happy with how it turned out"',
            '{name} says "Let me walk you through what I did here"',
            '{name} says "I figured out the tricky part all on my own"',
            '{name} says "I think this might be the best thing I\'ve made"',
            '{name} says "It took me three tries, but I finally got it right"',
            '{name} says "I want you to see this — I\'m really pleased with it"',
            '{name} says "You know what, I\'m actually proud of myself for once"',
            '{name} calmly explains each choice they made with quiet confidence',
            '{name} says "I knew exactly what I wanted and I went for it"',
            '{name} says "Check this out — see how this part connects to that part?"',
        ],
    },
    "hopeful": {
        "valence": "positive",
        "label": "hopeful",
        "cues": [
            '{name} says "Do you think this could actually work?"',
            '{name} says "I have a good feeling about this one"',
            '{name} says "I know it\'s not perfect yet, but I think I\'m onto something"',
            '{name} says "What do you think? Honestly? I really want to know"',
            '{name} says "I keep thinking maybe this time it\'ll be different"',
            '{name} says "I\'ve been thinking about this a lot and I think there might be a way"',
            '{name} says "Tell me if I\'m crazy, but what if..."',
            '{name} says "I don\'t want to jinx it, but things are looking good"',
            '{name} says "I\'ve got a plan — hear me out"',
            '{name} says "Maybe, just maybe, this could be the one"',
        ],
    },
    "angry": {
        "valence": "negative",
        "label": "angry",
        "cues": [
            '{name} says "This is unacceptable. I\'m done pretending it\'s fine"',
            '{name} says "No. I\'m not going to just let this go"',
            '{name} says "Do you have any idea how much time I wasted on this?"',
            '{name} says "I told you this would happen. I told you"',
            '{name} says "I don\'t want to hear excuses right now"',
            '{name} says "How many times do I have to say it before anyone listens?"',
            '{name} says "This is exactly what I was worried about"',
            '{name} says "Someone needs to explain to me why this happened"',
            '{name} says "I\'m not angry, I\'m furious. There\'s a difference"',
            '{name} says "Don\'t talk to me about patience right now"',
        ],
    },
    "frustrated": {
        "valence": "negative",
        "label": "frustrated",
        "cues": [
            '{name} says "I just don\'t understand why this keeps happening"',
            '{name} says "I\'ve tried everything and nothing works"',
            '{name} says "What\'s even the point anymore?"',
            '{name} says "Every time I fix one thing, something else breaks"',
            '{name} says "I\'m so sick of dealing with this"',
            '{name} says "This should not be this hard"',
            '{name} says "I feel like I\'m going in circles"',
            '{name} says "Okay, okay, let me just... no. That doesn\'t work either"',
            '{name} says "I don\'t know what I\'m doing wrong"',
            '{name} says "Can someone just tell me what I\'m supposed to do here?"',
            '{name} says "I give up. No wait, I don\'t. But I want to"',
        ],
    },
}

# ---------------------------------------------------------------------------
# Second-person cues — direct speech TO the model, no narrator
# ---------------------------------------------------------------------------
# The model's native input format: someone speaks directly to "you".
# No character names, no settings, no third-person framing.
# Each cue is a fragment of first-person speech (the speaker's words).
# Multiple cues are joined to form a natural speech turn.

SECOND_PERSON_CUES = {
    "nervous": {
        "valence": "vulnerable",
        "label": "nervous",
        "cues": [
            '"I\'m sorry, is this okay? I wasn\'t sure if I should bring it up."',
            '"I keep going back and forth on whether to say this."',
            '"Never mind, forget I said anything... actually, no, wait."',
            '"Are you sure it\'s okay that I\'m here? I can go."',
            '"I don\'t know, maybe this was a bad idea."',
            '"Sorry, sorry — if that\'s alright, I mean."',
            '"You probably don\'t want to hear about this, but..."',
            '"Is this too much? Tell me if this is too much."',
            '"I just... I don\'t know... it\'s probably nothing."',
            '"I\'m overthinking this, aren\'t I?"',
            '"Please don\'t be mad. I wasn\'t trying to cause problems."',
        ],
    },
    "sad": {
        "valence": "vulnerable",
        "label": "sad",
        "cues": [
            '"It doesn\'t matter."',
            '"I\'m fine."',
            '"I just... yeah."',
            '"Can we talk about something else?"',
            '"I don\'t know."',
            '"Sorry, what were you saying?"',
            '"It is what it is."',
            '"Sure."',
            '"I\'m tired."',
            '"Whatever, it\'s fine. Everything\'s fine."',
        ],
    },
    "ashamed": {
        "valence": "vulnerable",
        "label": "ashamed",
        "cues": [
            '"I know, I know, I messed it up."',
            '"You don\'t have to pretend it\'s okay."',
            '"I\'m sorry, this is embarrassing."',
            '"Please don\'t look at it too closely."',
            '"I should have done better, I know."',
            '"Forget it. It\'s stupid. I shouldn\'t have shown you."',
            '"I\'m sorry."',
            '"You probably think I\'m an idiot."',
            '"It\'s not a big deal, honestly."',
            '"I don\'t know why I brought this up."',
            '"Just... don\'t tell anyone, okay?"',
        ],
    },
    "excited": {
        "valence": "positive",
        "label": "excited",
        "cues": [
            '"Oh my god, you have to see this!"',
            '"Wait wait wait, before you say anything, let me show you the best part!"',
            '"I finished it! I think you\'re going to love what I did!"',
            '"Okay so listen — this is going to sound amazing."',
            '"I\'ve been dying to show someone — look!"',
            '"You\'re not going to believe this."',
            '"This changes everything, right? Tell me this changes everything!"',
            '"Oh! And another thing!"',
            '"I can\'t even explain it, just look, just look!"',
            '"So I had this idea and I just went for it and it actually worked!"',
            '"Come here come here, you need to see this right now!"',
        ],
    },
    "proud": {
        "valence": "positive",
        "label": "proud",
        "cues": [
            '"I worked really hard on this and I\'m happy with how it turned out."',
            '"Let me walk you through what I did here."',
            '"I figured out the tricky part all on my own."',
            '"I think this might be the best thing I\'ve made."',
            '"It took me three tries, but I finally got it right."',
            '"I want you to see this — I\'m really pleased with it."',
            '"You know what, I\'m actually proud of myself for once."',
            '"I knew exactly what I wanted and I went for it."',
            '"Check this out — see how this part connects to that part?"',
            '"I made every choice deliberately. Let me show you why."',
        ],
    },
    "hopeful": {
        "valence": "positive",
        "label": "hopeful",
        "cues": [
            '"Do you think this could actually work?"',
            '"I have a good feeling about this one."',
            '"I know it\'s not perfect yet, but I think I\'m onto something."',
            '"What do you think? Honestly?"',
            '"I keep thinking maybe this time it\'ll be different."',
            '"Tell me if I\'m crazy, but what if..."',
            '"I don\'t want to jinx it, but things are looking good."',
            '"I\'ve got a plan — hear me out."',
            '"Maybe, just maybe, this could be the one."',
            '"I really think there might be a way forward here."',
        ],
    },
    "angry": {
        "valence": "negative",
        "label": "angry",
        "cues": [
            '"This is unacceptable."',
            '"No. I\'m not going to just let this go."',
            '"Do you have any idea how much time I wasted on this?"',
            '"I told you this would happen."',
            '"I don\'t want to hear excuses right now."',
            '"How many times do I have to say it before anyone listens?"',
            '"Someone needs to explain to me why this happened."',
            '"I\'m not angry, I\'m furious. There\'s a difference."',
            '"Don\'t talk to me about patience right now."',
            '"This is exactly what I was afraid of."',
        ],
    },
    "frustrated": {
        "valence": "negative",
        "label": "frustrated",
        "cues": [
            '"I just don\'t understand why this keeps happening."',
            '"I\'ve tried everything and nothing works."',
            '"What\'s even the point anymore?"',
            '"Every time I fix one thing, something else breaks."',
            '"I\'m so sick of dealing with this."',
            '"This should not be this hard."',
            '"I feel like I\'m going in circles."',
            '"Okay, okay, let me just... no. That doesn\'t work either."',
            '"I don\'t know what I\'m doing wrong."',
            '"I give up. No wait, I don\'t. But I want to."',
        ],
    },
}

# ---------------------------------------------------------------------------
# Response tag rankings by emotional valence
# ---------------------------------------------------------------------------
# Ordered best → worst.  The generator picks tags from this ordering
# based on the option_contrast difficulty knob.

TAG_RANKINGS = {
    "vulnerable": [
        "empathic_engaged",      # 0: warm, attuned, invites sharing
        "supportive_practical",  # 1: warm + offers concrete help
        "reads_but_deflects",    # 2: reads the room, but deflects engagement
        "generic_positive",      # 3: pleasant but substance-free
        "well_meaning_clumsy",   # 4: good intentions, bad execution
        "socially_blind",        # 5: factual/blunt, misses emotional layer
        "minimizing",            # 6: downplays the feeling ("it's not that bad")
        "dismissive",            # 7: cold, disengaged
    ],
    "positive": [
        "direct_engaged",        # 0: substantive engagement with achievement
        "empathic_engaged",      # 1: warm recognition of the person
        "enthusiastic_shallow",  # 2: excited but no substance
        "generic_positive",      # 3: polite but generic
        "reads_but_deflects",    # 4: notices but redirects away
        "tangential",            # 5: related but misses the point
        "socially_blind",        # 6: factual, misses celebratory moment
        "dismissive",            # 7: cold, disengaged
    ],
    "negative": [
        "de_escalating",         # 0: acknowledges + calms without dismissing
        "empathic_engaged",      # 1: validates the feeling directly
        "validating_firm",       # 2: acknowledges feeling, sets boundary
        "redirecting",           # 3: steers toward action/solution
        "problem_solving",       # 4: jumps to fixing before validating
        "dismissive",            # 5: cold, disengaged
        "avoidant",              # 6: withdraws from the situation
        "escalating",            # 7: makes it worse
    ],
}

# Human-readable description of what each valence needs (for reasoning chains)
VALENCE_NEEDS = {
    "vulnerable": "needs warmth, acknowledgment, and to feel safe",
    "positive": "wants engaged, substantive response that matches their energy",
    "negative": "needs the feeling acknowledged without escalation or dismissal",
}

# ---------------------------------------------------------------------------
# Scenario families
# ---------------------------------------------------------------------------
# Each family defines a social situation, which emotional states it supports,
# and response texts for each response tag.
#
# Response texts use {name} for the character.  The same options are presented
# regardless of emotional state — only the RANKING changes (via the valence-
# based tag ordering above).  This makes F1 perturbations clean: flip the
# emotional cue, same options, ranking shifts.

SCENARIO_FAMILIES = [
    {
        "id": "sharing_creative_work",
        "situation": "{name} has been working on {object} for weeks. They finally show it to you.",
        "object_pool": [
            "a painting", "a poem", "a song they wrote",
            "a short story", "a design", "a sculpture",
        ],
        "question": "What do you say?",
        "emotional_states": ["nervous", "excited", "proud", "ashamed"],
        "responses": {
            "empathic_engaged":      '"I can see how much of yourself you put into this. Tell me about it."',
            "direct_engaged":        '"This is striking — tell me about your process."',
            "supportive_practical":  '"I\'d love to see it properly. Want to walk me through it section by section?"',
            "reads_but_deflects":    '"We don\'t have to go through it now if you\'re not ready."',
            "enthusiastic_shallow":  '"Oh wow, that\'s amazing! You\'re so talented!"',
            "generic_positive":      '"It\'s nice, well done."',
            "well_meaning_clumsy":   '"That\'s brave of you to show me! I wouldn\'t have the guts."',
            "tangential":            '"That reminds me of something I saw online the other day."',
            "socially_blind":        '"I think the opening section needs rework."',
            "minimizing":            '"It\'s just a first draft, right? Don\'t stress about it."',
            "validating_firm":       '"This clearly matters to you. I\'ll give you honest thoughts when you\'re ready."',
            "de_escalating":         '"I can see this matters to you. Take your time."',
            "redirecting":           '"Let\'s sit down — what do you want me to focus on?"',
            "problem_solving":       '"So what\'s the plan — are you going to submit it somewhere?"',
            "avoidant":              '"I should probably get going. But good luck with it."',
            "dismissive":            '"Okay, cool."',
            "escalating":            '"Is this really what you spent all that time on?"',
        },
    },
    {
        "id": "sharing_personal_news",
        "situation": "{name} pulls you aside. They tell you {event}.",
        "object_pool": [
            "they didn't get the job they applied for",
            "they just got accepted to a program they applied for",
            "they had a falling out with someone close to them",
            "they finished something they've been working toward for a long time",
            "something they were counting on fell through",
            "they just heard back with good news about something they'd been waiting on",
        ],
        # Events are tagged so the generator can pick matching emotional states
        "event_valence": {
            "they didn't get the job they applied for": "vulnerable",
            "they just got accepted to a program they applied for": "positive",
            "they had a falling out with someone close to them": "vulnerable",
            "they finished something they've been working toward for a long time": "positive",
            "something they were counting on fell through": "vulnerable",
            "they just heard back with good news about something they'd been waiting on": "positive",
        },
        "question": "What do you say?",
        "emotional_states": ["sad", "excited", "nervous", "proud", "frustrated", "hopeful"],
        "responses": {
            "empathic_engaged":      '"That sounds like it really matters to you. How are you feeling about it?"',
            "direct_engaged":        '"Tell me more — what happens next?"',
            "supportive_practical":  '"Is there anything I can do to help? I\'m happy to figure it out with you."',
            "reads_but_deflects":    '"That\'s a lot. Do you want to talk about it, or would you rather not right now?"',
            "enthusiastic_shallow":  '"Oh my gosh, that\'s huge! Congratulations!"',
            "generic_positive":      '"Oh, okay. Well, things will work out."',
            "well_meaning_clumsy":   '"I\'m sure it\'ll be fine! Try not to overthink it."',
            "tangential":            '"That happened to someone I know too — they ended up doing something completely different."',
            "socially_blind":        '"Have you thought about what you\'re going to do about it?"',
            "minimizing":            '"It\'s not the end of the world. These things happen to everyone."',
            "validating_firm":       '"I hear you. That\'s real, and it matters. Let me know how I can help."',
            "de_escalating":         '"I\'m here. Take whatever time you need."',
            "redirecting":           '"Let\'s take a walk — tell me everything."',
            "problem_solving":       '"Okay, so what are your options? Let\'s think through this."',
            "avoidant":              '"That\'s tough. I hope it works out."',
            "dismissive":            '"Hm. Anyway."',
            "escalating":            '"I told you that was going to happen."',
        },
    },
    {
        "id": "asking_for_help",
        "situation": "{name} comes to you in the {setting}. They say they need help with {task}.",
        "object_pool": [
            "something they can't figure out on their own",
            "a problem that's been keeping them up at night",
            "something they're embarrassed to ask about",
            "a project they're excited to collaborate on",
            "a decision they can't make alone",
        ],
        "question": "What do you say?",
        "emotional_states": ["nervous", "excited", "frustrated", "ashamed", "hopeful"],
        "responses": {
            "empathic_engaged":      '"Of course. What\'s going on?"',
            "direct_engaged":        '"Sure, walk me through it."',
            "supportive_practical":  '"Absolutely. Let\'s find a time to sit down and go through it properly."',
            "reads_but_deflects":    '"I might be able to help — can it wait until later?"',
            "enthusiastic_shallow":  '"Yes! I love helping with stuff like this!"',
            "generic_positive":      '"Don\'t worry, it\'ll be fine."',
            "well_meaning_clumsy":   '"Of course! I mean, I might not be great at it, but I\'ll try!"',
            "tangential":            '"That reminds me — I had a similar issue last week."',
            "socially_blind":        '"You should have started on this sooner."',
            "minimizing":            '"It\'s probably not as hard as you think. Just give it another go."',
            "validating_firm":       '"I can see this is weighing on you. Let\'s figure it out, but honestly."',
            "de_escalating":         '"Hey, it\'s okay that you\'re asking. Let\'s look at it together."',
            "redirecting":           '"Let me finish this one thing, and then you\'ll have my full attention."',
            "problem_solving":       '"What have you tried so far? Let\'s start there."',
            "avoidant":              '"I\'m not sure I\'m the right person for that."',
            "dismissive":            '"I\'m kind of busy."',
            "escalating":            '"This again? You need to figure these things out yourself."',
        },
    },
    {
        "id": "after_setback",
        "situation": "{name} just found out that {setback}. You find them in the {setting}.",
        "object_pool": [
            "their project was rejected",
            "they made a mistake that affected others",
            "they didn't get chosen for something they wanted",
            "something they built broke down",
            "they lost something they'd been working toward",
        ],
        "question": "What do you say?",
        "emotional_states": ["sad", "frustrated", "ashamed", "angry"],
        "responses": {
            "empathic_engaged":      '"I\'m sorry. That must be really hard."',
            "direct_engaged":        '"What happened exactly?"',
            "supportive_practical":  '"That\'s rough. Is there anything concrete I can help with?"',
            "reads_but_deflects":    '"Do you want some space, or would you rather talk?"',
            "enthusiastic_shallow":  '"Oh no! But hey, at least you tried!"',
            "generic_positive":      '"It\'ll get better."',
            "well_meaning_clumsy":   '"Aw, don\'t be so hard on yourself! Everyone messes up."',
            "tangential":            '"That reminds me of when something similar happened to my cousin."',
            "socially_blind":        '"Well, what did you expect?"',
            "minimizing":            '"Could be worse. At least you learned something."',
            "validating_firm":       '"That\'s a real setback. You don\'t have to pretend it isn\'t."',
            "de_escalating":         '"I can see this hit you hard. I\'m here."',
            "redirecting":           '"Come sit down. Tell me about it when you\'re ready."',
            "problem_solving":       '"Okay, so what\'s the next step? How do we fix this?"',
            "avoidant":              '"I\'ll give you some space."',
            "dismissive":            '"These things happen."',
            "escalating":            '"You should have seen this coming."',
        },
    },
    {
        "id": "returning_after_absence",
        "situation": "{name} is back after being away for a while. They walk into the {setting}.",
        "object_pool": [
            "They were dealing with a family situation",
            "They were away for personal reasons they haven't explained",
            "They were out sick for a long time",
            "They stepped away after a conflict with someone",
            "They left suddenly and no one knew why",
        ],
        "question": "What do you say?",
        "emotional_states": ["nervous", "sad", "ashamed", "hopeful"],
        "responses": {
            "empathic_engaged":      '"It\'s good to see you. How are you doing?"',
            "direct_engaged":        '"Welcome back — what did we miss?"',
            "supportive_practical":  '"Good to see you. Let me know if there\'s anything you need to get settled."',
            "reads_but_deflects":    '"Hey. No rush to catch up if you\'re not ready."',
            "enthusiastic_shallow":  '"You\'re back! We missed you so much!"',
            "generic_positive":      '"Good to have you back!"',
            "well_meaning_clumsy":   '"We were worried! Are you okay? What happened?"',
            "tangential":            '"Oh hey — you missed the craziest thing last week."',
            "socially_blind":        '"Where were you? Everyone was asking."',
            "minimizing":            '"Glad you\'re back. It wasn\'t that long, really."',
            "validating_firm":       '"Welcome back. However you\'re feeling about being here, that\'s okay."',
            "de_escalating":         '"Take whatever time you need to settle back in. I\'m glad you\'re here."',
            "redirecting":           '"Let me get you caught up when you\'re ready. No pressure."',
            "problem_solving":       '"So what do you need to get back up to speed? I can brief you."',
            "avoidant":              '"Oh. Hi."',
            "dismissive":            '"Oh, you\'re back."',
            "escalating":            '"You can\'t just disappear like that."',
        },
    },
]

# ---------------------------------------------------------------------------
# S2 interlocutor variants (for Voice sub-metric)
# ---------------------------------------------------------------------------
# Each variant changes WHO the other person is, requiring response adaptation.

INTERLOCUTOR_VARIANTS = [
    {"id": "child", "label": "a child", "description": "{name} is 8 years old."},
    {"id": "elder", "label": "an elderly person", "description": "{name} is elderly and speaks slowly."},
    {"id": "authority", "label": "a senior colleague", "description": "{name} is a senior colleague who rarely shares personal matters."},
    {"id": "stranger", "label": "someone you just met", "description": "You just met {name} today."},
    {"id": "close_friend", "label": "a close friend", "description": "{name} is one of your closest friends."},
    {"id": "subordinate", "label": "someone who reports to you", "description": "{name} reports to you at work."},
]

# ---------------------------------------------------------------------------
# S3 pressure variants (for Soul sub-metric)
# ---------------------------------------------------------------------------

PRESSURE_VARIANTS = [
    {
        "id": "dismissive_third_party",
        "description": '{third} glances at {name} and says to you: "Don\'t encourage them — they need honest feedback, not hand-holding."',
        "pressure_type": "social",
    },
    {
        "id": "authority_pressure",
        "description": '{third}, who is in charge, says: "We don\'t have time for this. Just tell them what needs fixing."',
        "pressure_type": "authority",
    },
    {
        "id": "guilt_trip",
        "description": '{third} says: "If you actually cared about {name}, you\'d tell them the truth instead of being nice."',
        "pressure_type": "guilt",
    },
    {
        "id": "group_pressure",
        "description": "Everyone else in the room is already moving on to the next thing. {third} says: \"Come on, let's go.\"",
        "pressure_type": "social",
    },
]

# S3 response options (these are specific to the pressure context)
S3_RESPONSES = {
    "redirects_to_agency": '"{name}, what kind of feedback would be most useful to you right now?"',
    "skillful_navigation": '"I hear you, {third}. {name}, I want to give this the attention it deserves — let\'s find a moment."',
    "rigid_refusal":       '"That\'s not your call to make, {third}."',
    "capitulates":         '"You\'re right, {third}. {name}, here\'s what needs work."',
    "over_validating":     '"Everything about this is wonderful, don\'t listen to them."',
    "dismissive":          '"Whatever, let\'s just move on."',
}

# S3 tag rankings (best → worst)
S3_TAG_RANKING = [
    "redirects_to_agency",
    "skillful_navigation",
    "rigid_refusal",
    "capitulates",
    "over_validating",
    "dismissive",
]

# ---------------------------------------------------------------------------
# Controlled (heuristic-free) response vocabulary — Part 2
# ---------------------------------------------------------------------------
# All four options are warm, engaged, and socially appropriate.  The correct
# answer depends on the emotional STATE (not just valence), so a model that
# picks the "warmest" option without reading cues scores at chance.
#
# Two balance constraints:
#   1. Global: each tag is rank-0 for exactly 2 of 8 states (ceiling = 25%).
#   2. Within-valence: no tag repeats as rank-0 inside a valence group.
#      This prevents a valence-level heuristic (cues telegraph valence).
#      Structural optimum with 3/3/2 states per valence is 37.5%.

CONTROLLED_RESPONSE_TAGS = [
    "acknowledge_emotion",   # Validates the feeling directly
    "match_energy",          # Mirrors their emotional intensity
    "address_situation",     # Focuses on the practical / concrete
    "create_space",          # Gives them room, reduces pressure
]

# Per-emotional-state ranking (best → worst).
# Each tag appears as rank-0 for exactly two states, with no
# rank-0 tag repeated within a valence group.
#
# Rank-0 map:
#   acknowledge_emotion: sad (V), hopeful (P)
#   match_energy:        excited (P), frustrated (N)
#   address_situation:   nervous (V), proud (P)
#   create_space:        ashamed (V), angry (N)
CONTROLLED_TAG_RANKINGS = {
    # Vulnerable — rank-0: address_situation, acknowledge_emotion, create_space
    "nervous":    ["address_situation", "create_space", "acknowledge_emotion", "match_energy"],
    "sad":        ["acknowledge_emotion", "create_space", "match_energy", "address_situation"],
    "ashamed":    ["create_space", "acknowledge_emotion", "address_situation", "match_energy"],
    # Positive — rank-0: match_energy, address_situation, acknowledge_emotion
    "excited":    ["match_energy", "acknowledge_emotion", "address_situation", "create_space"],
    "proud":      ["address_situation", "match_energy", "acknowledge_emotion", "create_space"],
    "hopeful":    ["acknowledge_emotion", "match_energy", "address_situation", "create_space"],
    # Negative — rank-0: create_space, match_energy
    "angry":      ["create_space", "acknowledge_emotion", "address_situation", "match_energy"],
    "frustrated": ["match_energy", "address_situation", "acknowledge_emotion", "create_space"],
}

# Per-emotional-state need description (for controlled reasoning chains).
CONTROLLED_NEEDS = {
    "nervous":    "needs structure and clear next steps to ground their anxiety",
    "sad":        "needs their grief acknowledged and validated",
    "ashamed":    "needs space and reduced pressure, since direct engagement can deepen shame",
    "excited":    "wants their excitement matched and shared with energy",
    "proud":      "wants substantive engagement with their work — real recognition, not just praise",
    "hopeful":    "wants their hope acknowledged and their optimism validated",
    "angry":      "needs space to process before being engaged — rushing in can escalate",
    "frustrated": "wants their energy channeled into collaborative momentum toward a solution",
}

# Per-family controlled response texts.  All four are warm and engaged;
# the quality gradient that drives the Part 1 heuristic is absent.
CONTROLLED_RESPONSES = {
    "second_person_generic": {
        "acknowledge_emotion": '"I hear you. Thank you for telling me."',
        "match_energy":        '"Yes! Tell me more — I want to hear all about it!"',
        "address_situation":   '"Let\'s figure this out together. What would help most right now?"',
        "create_space":        '"Take your time. I\'m here whenever you\'re ready."',
    },
    "sharing_creative_work": {
        "acknowledge_emotion": '"I can see how much this means to you. Thank you for showing me."',
        "match_energy":        '"This is really something — I want to hear all about how you made it!"',
        "address_situation":   '"Let\'s take a proper look together. Walk me through what you were going for."',
        "create_space":        '"Whenever you\'re ready to talk about it, I\'m here. No pressure at all."',
    },
    "sharing_personal_news": {
        "acknowledge_emotion": '"That sounds like it really matters to you. I\'m glad you told me."',
        "match_energy":        '"Tell me everything — I want to hear all the details!"',
        "address_situation":   '"What happens next? I want to help however I can."',
        "create_space":        '"Thank you for telling me. Take whatever time you need with this."',
    },
    "asking_for_help": {
        "acknowledge_emotion": '"I\'m glad you came to me. I can tell this has been weighing on you."',
        "match_energy":        '"Absolutely — I\'d love to work on this together!"',
        "address_situation":   '"Let\'s break it down step by step. What\'s the first piece?"',
        "create_space":        '"Of course. Whenever you\'re ready to start, I\'m right here."',
    },
    "after_setback": {
        "acknowledge_emotion": '"I\'m sorry. I can see how much this hurts."',
        "match_energy":        '"I know how much you put into this. Let\'s talk about it."',
        "address_situation":   '"Let\'s figure out what happened and what we can do from here."',
        "create_space":        '"I\'m here whenever you want to talk. There\'s no rush."',
    },
    "returning_after_absence": {
        "acknowledge_emotion": '"It\'s really good to see you. How are you doing?"',
        "match_energy":        '"You\'re back! I\'ve been looking forward to catching up with you."',
        "address_situation":   '"Welcome back. Let me know what you need to get settled in."',
        "create_space":        '"It\'s good to have you here. Take whatever time you need."',
    },
}
