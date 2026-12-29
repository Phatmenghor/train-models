"""Khmer for the hub's and job table's own English strings. Anything not listed stays as it is."""
from __future__ import annotations

import re

from desktop import i18n

KM = {
    "NOT CHOSEN": "មិនទាន់ជ្រើស",
    "choose folder": "ជ្រើសថត",
    "Choose where finished videos go, then add them again": "ជ្រើសថតសម្រាប់វីដេអូដែលរួច រួចបន្ថែមម្តងទៀត",
    'Start Group': 'ចាប់ផ្ដើមថត',
    'Set Reference': 'ជ្រើសឯកសារយោង',
    'Export Ref': 'នាំចេញយោង',
    'Open Output': 'បើកលទ្ធផល',
    'Remove Group': 'ដកថត',
    'Ref: Active': 'យោង៖ មាន',
    'Ref: New': 'យោង៖ ថ្មី',
    'Other videos': 'វីដេអូផ្សេង',
    'Folders of films': 'ថតភាពយន្ត',
    'Export Reference': 'នាំចេញឯកសារយោង',
    'Select Reference File': 'ជ្រើសឯកសារយោង',
    'Reference saved': 'បានរក្សាទុកឯកសារយោង',
    'Reference applied': 'បានប្រើឯកសារយោង',
    'Also save subtitles (.srt)': 'រក្សាទុកអក្សររត់ (.srt) ផង',
    'QUEUE': 'ជួរ',
    'OUTPUTS': 'លទ្ធផល',
    '⏸ PAUSE': '⏸ ផ្អាក',
    'All': 'ទាំងអស់',
    'Failed': 'បរាជ័យ',
    'Search videos': 'ស្វែងរកវីដេអូ',
    '+ Add Videos': '+ បន្ថែមវីដេអូ',
    '+ Add Folder': '+ បន្ថែមថត',
    'Import List (.txt)': 'នាំចូលបញ្ជី (.txt)',
    'Select All': 'ជ្រើសទាំងអស់',
    'Remove Selected': 'ដកចេញ',
    'Retry Selected': 'ធ្វើម្ដងទៀត',
    'Move to Top': 'ទៅលើគេ',
    'Skip already finished': 'រំលងដែលរួចហើយ',
    'Keep subfolders': 'រក្សាថតរង',
    'Start Queue': 'ចាប់ផ្ដើមជួរ',
    'Retry Failed': 'ធ្វើដែលបរាជ័យ',
    'Clear Done': 'សម្អាតដែលរួច',
    'Video': 'វីដេអូ',
    'Stage': 'ដំណាក់កាល',
    'Actions': 'សកម្មភាព',
    'RUNNING': 'ដំណើរការ',
    'CANCELLED': 'បានបោះបង់',
    'done': 'រួច',
    'Active': 'កំពុងធ្វើ',
    'Queue paused': 'ជួរបានផ្អាក',
    'Drop videos or folders here, or press + Add Videos': 'ទម្លាក់វីដេអូ ឬថតនៅទីនេះ ឬចុច + បន្ថែមវីដេអូ',
    'Drop videos or folders to add to queue': 'ទម្លាក់វីដេអូ ឬថត ដើម្បីបន្ថែមទៅជួរ',
    'Play': 'ចាក់',
    'Folder': 'ថត',
    'Remove from list': 'ដកចេញពីបញ្ជី',
    'Open .srt': 'បើក .srt',
    'Reveal in Finder': 'បង្ហាញក្នុង Finder',
    'Re-dub Voices (0 API)': 'បញ្ចូលសំឡេងឡើងវិញ (0 API)',
    'Finished videos appear here.': 'វីដេអូដែលរួចរាល់នឹងបង្ហាញនៅទីនេះ។',
    'Added': 'បានបន្ថែម',
    'videos': 'វីដេអូ',
    'duplicates skipped': 'ស្ទួន បានរំលង',
    'unreadable': 'អានមិនបាន',
    'No videos found': 'រកមិនឃើញវីដេអូ',
    'Re-voicing queued': 'បានដាក់ជួរបញ្ចូលសំឡេងឡើងវិញ',
    'Gemini Total': 'Gemini សរុប',
    'Choose films': 'ជ្រើសរើសភាពយន្ត',
    'Folder of films': 'ថតភាពយន្ត',
    'Inspect': 'ពិនិត្យ',
    'Extract audio': 'ស្រង់សំឡេង',
    'Scenes': 'ឈុត',
    'Vocal split': 'បំបែកសំឡេង',
    'Speech to text': 'សំឡេងទៅអក្សរ',
    'Speakers': 'អ្នកនិយាយ',
    'Translate': 'បកប្រែ',
    'Voice': 'សំឡេង',
    'Mix': 'លាយសំឡេង',
    'Subtitles': 'អក្សររត់',
    'Mux': 'ផ្គុំវីដេអូ',
    'Checks': 'ត្រួតពិនិត្យ',
    # controls and drawer labels
    "Dub + video": "បញ្ចូលសំឡេង និងវីដេអូ", "Voice-over only": "តែសំឡេង", "Subtitles only": "តែអក្សររត់",
    "Subtitle Editor": "កែអក្សររត់", "Jobs": "ការងារ", "Models": "ម៉ូដែល", "Gemini Keys": "កូនសោ Gemini",
    "Reports": "របាយការណ៍", "app data": "ក្នុងកម្មវិធី", "Mode": "របៀប", "Lines per request": "បន្ទាត់ក្នុងមួយសំណើ",
    "Batches at once": "សំណើក្នុងពេលតែមួយ", "Progress": "វឌ្ឍនភាព", "Voice Mode": "របៀបសំឡេង",
    "Voice Design": "រចនាសំឡេង", "Clone from Speaker Clip": "ចម្លងពីសំឡេងគំរូ", "Voice design": "ការពិពណ៌នាសំឡេង",
    "Style / emotion": "រចនាបថ / អារម្មណ៍", "Speaker clip": "សំឡេងគំរូ", "Clip transcript": "អត្ថបទសំឡេងគំរូ",
    "Character": "តួអង្គ", "Voice preset": "ប្រភេទសំឡេង", "Automatic": "ស្វ័យប្រវត្តិ", "Boy": "ក្មេងប្រុស",
    "Girl": "ក្មេងស្រី", "Man Lead": "តួឯកប្រុស", "Woman Lead": "តួឯកស្រី", "Father/Mother": "ឪពុក/ម្តាយ",
    "Antagonist": "តួកាច", "Narrator": "អ្នកនិទាន", "Play actor's clip": "ស្តាប់សំឡេងតួសម្តែង",
    "I may clone these actors": "ខ្ញុំមានសិទ្ធិចម្លងសំឡេងពួកគេ", "Check Gemini latency": "ពិនិត្យល្បឿន Gemini",
    "Copy Compact Prompt": "ចម្លងសំណើ", "Export All (.txt)": "នាំចេញទាំងអស់ (.txt)",
    "Open gemini.google.com": "បើក gemini.google.com", "Paste Reply && Merge": "បិទភ្ជាប់ចម្លើយ",
    "Resume dubbing": "បន្តបញ្ចូលសំឡេង", "Choose films…": "ជ្រើសរើសភាពយន្ត…",
    "Add a folder of films…": "បន្ថែមថតភាពយន្ត…", "Choose output folder…": "ជ្រើសរើសថតលទ្ធផល…",
    "Open Subtitle Editor": "បើកកម្មវិធីកែអក្សររត់", "Show terminal": "បង្ហាញកំណត់ហេតុ",
    "Open output folder": "បើកថតលទ្ធផល", "Gemini Web reply: id|khmer lines": "ចម្លើយពី Gemini Web",
    # status messages
    "Inspecting the video": "កំពុងពិនិត្យវីដេអូ", "Extracting audio tracks": "កំពុងទាញសំឡេង",
    "Finding scene changes": "កំពុងរកការប្តូរឈុត", "Separating voices from music": "កំពុងបំបែកសំឡេងពីតន្ត្រី",
    "Transcribing Chinese speech": "កំពុងសរសេរសំដីចិន", "Identifying speakers": "កំពុងសម្គាល់អ្នកនិយាយ",
    "Translating into Khmer": "កំពុងបកប្រែជាខ្មែរ", "Voicing Khmer lines": "កំពុងបញ្ចេញសំឡេងខ្មែរ",
    "Mixing the sound track": "កំពុងលាយសំឡេង", "Writing subtitles": "កំពុងសរសេរអក្សររត់",
    "Rendering the video": "កំពុងបង្កើតវីដេអូ", "Checking the result": "កំពុងពិនិត្យលទ្ធផល",
    "Starting": "កំពុងចាប់ផ្តើម", "Ready: choose a film": "រួចរាល់៖ ជ្រើសរើសភាពយន្ត", "Completed": "បានបញ្ចប់",
    "Cancelled": "បានបោះបង់", "Paused": "បានផ្អាក", "Queued for retry": "រង់ចាំសាកម្តងទៀត",
    "Only text is sent to Gemini; audio and video stay on this computer.":
        "ផ្ញើតែអត្ថបទទៅ Gemini ប៉ុណ្ណោះ សំឡេង និងវីដេអូនៅលើកុំព្យូទ័រនេះ។",
    "Only clone a voice you have permission to use.": "ចម្លងតែសំឡេងដែលអ្នកមានសិទ្ធិប្រើ។",
    "No transcript yet": "មិនទាន់មានអត្ថបទ", "No characters yet": "មិនទាន់មានតួអង្គ",
    "Every line is translated.": "បានបកប្រែគ្រប់បន្ទាត់ហើយ។",
    # drawer facts and node states
    "Status": "ស្ថានភាព", "Device": "ឧបករណ៍", "Model": "ម៉ូដែល", "Version": "កំណែ", "Path": "ទីតាំង",
    "Ready": "រួចរាល់", "Running": "កំពុងដំណើរការ", "Missing": "ខ្វះ", "Error": "មានបញ្ហា", "Done": "រួច",
    "Waiting": "រង់ចាំ", "Idle": "ទំនេរ",
    # job types and stages
    "movie": "ភាពយន្ត", "train": "បណ្តុះបណ្តាល", "model_download": "ទាញយកម៉ូដែល", "export_package": "នាំចេញ",
    "translate_text": "បកប្រែអត្ថបទ", "voice_preview": "ស្តាប់សំឡេង", "dataset_import": "នាំចូលទិន្នន័យ",
    "dataset_validate": "ពិនិត្យទិន្នន័យ", "probe": "ពិនិត្យ", "extract": "ទាញសំឡេង", "scenes": "ឈុត",
    "separate": "បំបែកសំឡេង", "transcribe": "សរសេរសំដី", "speakers": "អ្នកនិយាយ", "translate": "បកប្រែ",
    "synthesize": "បញ្ចេញសំឡេង", "mix": "លាយសំឡេង", "subtitles": "អក្សររត់", "render": "បង្កើតវីដេអូ",
    "validate": "ផ្ទៀងផ្ទាត់",
    # short words on the node cards
    "READY": "រួចរាល់", "MISSING": "ខ្វះ", "WAITING": "រង់ចាំ", "NO FILE": "គ្មានឯកសារ", "NO KEY": "គ្មានកូនសោ",
    "NOT INSTALLED": "មិនទាន់ដំឡើង", "IDLE": "ទំនេរ", "WATCHING": "កំពុងតាមដាន", "APP DATA": "ក្នុងកម្មវិធី",
    "INSPECTING": "ពិនិត្យ", "EXTRACTING": "ទាញសំឡេង", "SCENES": "ឈុត", "SPLITTING": "បំបែកសំឡេង",
    "TRANSCRIBING": "សរសេរសំដី", "SPEAKERS": "អ្នកនិយាយ", "TRANSLATING": "កំពុងបកប្រែ", "VOICING": "បញ្ចេញសំឡេង",
    "MIXING": "លាយសំឡេង", "SUBTITLES": "អក្សររត់", "RENDERING": "បង្កើតវីដេអូ", "CHECKING": "ផ្ទៀងផ្ទាត់",
    "TEXT ONLY": "តែអត្ថបទ", "young woman, gentle voice": "ស្ត្រីវ័យក្មេង សំឡេងទន់ភ្លន់",
    "a recording you may clone": "សំឡេងដែលអ្នកមានសិទ្ធិចម្លង",
    "exact words in the clip (optional)": "ពាក្យពិតក្នុងសំឡេង (ស្រេចចិត្ត)",
    "Input Video": "វីដេអូចូល", "FFmpeg Inspect": "ពិនិត្យ FFmpeg", "Batch Queue": "ជួរការងារ",
    "Output Folder": "ថតលទ្ធផល", "Vocal Split": "បំបែកសំឡេង", "Whisper ASR": "Whisper សរសេរសំដី",
    "Diarization": "បែងចែកអ្នកនិយាយ", "Memory & Jobs": "ប្រវត្តិការងារ", "Gemini Translate": "Gemini បកប្រែ",
    "VoxCPM2 Voice": "សំឡេង VoxCPM2", "Live Monitor": "តាមដានផ្ទាល់", "FFmpeg Mux": "ផ្គុំ FFmpeg",
    "Export Output": "នាំចេញ", "Final Ready": "រួចរាល់", "STUDIO": "ស្ទូឌីយោ",
    "Gemini API (Auto)": "Gemini API (ស្វ័យប្រវត្តិ)", "Gemini Web (Pro Bridge)": "Gemini Web (ដោយដៃ)",
    "cfg_value": "កម្រិតតាមការណែនាំ (cfg)", "inference_timesteps": "ចំនួនជំហានបង្កើតសំឡេង",
    "DONE": "រួច", "CACHED": "មានស្រាប់", "Total": "សរុប", "Quota tier": "ប្រភេទគណនី",
    "Quota left today (app's estimate)": "កូតានៅសល់ថ្ងៃនេះ (ប៉ាន់ស្មាន)", "Quota left": "កូតានៅសល់", "Send frames to Gemini": "ផ្ញើរូបភាពទៅ Gemini",
    "Bank voice": "សំឡេងក្នុងបណ្ណាល័យ", "When angry": "ពេលខឹង", "When excited": "ពេលរំភើប", "When warm": "ពេលកក់ក្តៅ",
    "Sound effect": "បែបផែនសំឡេង", "Play bank voice": "ស្ដាប់សំឡេង", "Import a voice…": "បញ្ចូលសំឡេង…",
    "Re-voice this character": "បញ្ចេញសំឡេងតួនេះឡើងវិញ", "Same as usual": "ដូចធម្មតា", "Telephone": "ទូរស័ព្ទ",
    "Loudspeaker hall": "ឧបករណ៍បំពងសំឡេង", "Room": "ក្នុងបន្ទប់", "Voice name": "ឈ្មោះសំឡេង", "Age and sex": "អាយុ និងភេទ",
    "Choose a 3 to 8 second recording": "ជ្រើសរើសសំឡេង ៣ ដល់ ៨ វិនាទី",
    "Do you have permission from this person to use their voice?": "តើអ្នកមានការអនុញ្ញាតឱ្យប្រើសំឡេងរបស់មនុស្សនេះឬទេ?",
    "Text and one small frame per line are sent to Gemini; audio and video files stay on this computer.":
        "អត្ថបទ និងរូបភាពតូចមួយក្នុងមួយជួរត្រូវបានផ្ញើទៅ Gemini។ ឯកសារសំឡេង និងវីដេអូនៅលើកុំព្យូទ័រនេះ។", "FAILED": "បរាជ័យ", "PAUSED": "បានផ្អាក", "STARTING": "ចាប់ផ្តើម",
}
_PATTERNS = ((r"(\d+) QUEUED", r"\1 រង់ចាំ"), (r"(\d+) FILMS?", r"\1 ការងារ"), (r"(\w+) SELECTED", r"បានជ្រើស \1"),
             (r"(\d+/\d+) batches cached · (\d+) lines left", r"រួច \1 សំណើ · នៅសល់ \2 បន្ទាត់"))


def say(text: str) -> str:
    """`text` in the interface language; unknown strings are returned unchanged."""
    if i18n.language() != "km" or not text:
        return text
    if text in KM:
        return KM[text]
    for pattern, replacement in _PATTERNS:
        if re.fullmatch(pattern, text):
            return re.sub(pattern, replacement, text)
    head, separator, tail = text.partition(" · ")
    return KM.get(head, head) + separator + tail if separator else text


def localize(root) -> None:
    """Translate the fixed texts of every label, button, choice and menu under `root`."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QToolButton

    for kind in (QLabel, QPushButton, QToolButton, QCheckBox):
        for widget in root.findChildren(kind):
            widget.setText(say(widget.text()))
    for combo in root.findChildren(QComboBox):
        for index in range(combo.count()):
            combo.setItemText(index, say(combo.itemText(index)))
    for kind in (QLineEdit, QPlainTextEdit):
        for field in root.findChildren(kind):
            field.setPlaceholderText(say(field.placeholderText()))
    for button in root.findChildren(QToolButton):
        for action in button.menu().actions() if button.menu() else ():
            action.setText(say(action.text()))
