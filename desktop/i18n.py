"""All user-visible text, English and Khmer. `tr(key)` falls back to the key for server field names."""
from __future__ import annotations

LANGUAGES = {"en": "English", "km": "ភាសាខ្មែរ"}
_current = "en"

# key: (English, Khmer)
TEXT: dict[str, tuple[str, str]] = {
    # pages
    "app": ("Shadow AI Studio", "Shadow AI Studio"),
    "dashboard": ("Dashboard", "ផ្ទាំងគ្រប់គ្រង"), "models": ("Models", "ម៉ូដែល"),
    "datasets": ("Datasets", "សំណុំទិន្នន័យ"), "training": ("Training", "ការបណ្តុះបណ្តាល"),
    "optimization": ("Optimization", "ការបង្រួម និងបង្កើនល្បឿន"), "translation": ("Translation Test", "សាកល្បងការបកប្រែ"),
    "voice": ("Voice Test", "សាកល្បងសំឡេង"), "asr": ("Speech Recognition", "ការស្គាល់សំដី"),
    "speaker": ("Speaker Test", "សាកល្បងអ្នកនិយាយ"), "audio": ("Audio Separation", "ការបំបែកសំឡេង"),
    "movie": ("Movie Test", "សាកល្បងភាពយន្ត"), "evaluation": ("Evaluation", "ការវាយតម្លៃ"),
    "benchmarks": ("Benchmarks", "ការវាស់ស្ទង់ល្បឿន"), "reports": ("Reports & Exports", "របាយការណ៍ និងការនាំចេញ"),
    "jobs": ("Jobs & Logs", "ការងារ និងកំណត់ហេតុ"), "settings": ("Settings", "ការកំណត់"),
    # common
    "loading": ("Loading…", "កំពុងផ្ទុក…"), "empty": ("Nothing here yet.", "មិនទាន់មានទិន្នន័យទេ។"),
    "error": ("Error", "កំហុស"), "refresh": ("Refresh", "ផ្ទុកឡើងវិញ"), "start": ("Start", "ចាប់ផ្តើម"),
    "pause": ("Pause", "ផ្អាក"), "resume": ("Resume", "បន្ត"), "cancel": ("Cancel", "បោះបង់"),
    "retry": ("Retry", "ព្យាយាមម្តងទៀត"), "logs": ("Logs", "កំណត់ហេតុ"), "result": ("Result", "លទ្ធផល"),
    "open_output": ("Open output", "បើកលទ្ធផល"), "search": ("Search", "ស្វែងរក"), "all": ("All", "ទាំងអស់"),
    "previous": ("Previous", "មុន"), "next": ("Next", "បន្ទាប់"), "page": ("Page", "ទំព័រ"),
    "close": ("Close", "បិទ"), "save": ("Save", "រក្សាទុក"), "apply": ("Apply", "អនុវត្ត"),
    "browse": ("Browse…", "ជ្រើសរើស…"), "uploading": ("Uploading…", "កំពុងផ្ទុកឡើង…"),
    "advanced": ("Show advanced options", "បង្ហាញជម្រើសកម្រិតខ្ពស់"), "saved_to": ("Saved to", "បានរក្សាទុកនៅ"),
    "open": ("Save and open", "រក្សាទុក ហើយបើក"), "queued_job": ("Job queued", "បានដាក់ការងារចូលជួរ"),
    "required": ("This field is required", "ត្រូវតែបំពេញប្រអប់នេះ"), "done": ("Done", "រួចរាល់"),
    "no_outputs": ("This job has no output files.", "ការងារនេះគ្មានឯកសារលទ្ធផលទេ។"),
    "select_row": ("Select a row first", "សូមជ្រើសរើសជួរមួយជាមុនសិន"),
    "default": ("(default)", "(លំនាំដើម)"), "yes": ("Yes", "បាទ/ចាស"), "no": ("No", "ទេ"),
    # job states
    "pending": ("Pending", "រង់ចាំ"), "queued": ("Queued", "ក្នុងជួរ"), "preparing": ("Preparing", "កំពុងរៀបចំ"),
    "running": ("Running", "កំពុងដំណើរការ"), "pausing": ("Pausing", "កំពុងផ្អាក"), "paused": ("Paused", "បានផ្អាក"),
    "resuming": ("Resuming", "កំពុងបន្ត"), "cancelling": ("Cancelling", "កំពុងបោះបង់"),
    "cancelled": ("Cancelled", "បានបោះបង់"), "failed": ("Failed", "បរាជ័យ"), "completed": ("Completed", "បានបញ្ចប់"),
    # columns and fields
    "id": ("ID", "លេខសម្គាល់"), "type": ("Type", "ប្រភេទ"), "status": ("Status", "ស្ថានភាព"),
    "progress": ("Progress", "វឌ្ឍនភាព"), "stage": ("Stage", "ដំណាក់កាល"), "message": ("Message", "សារ"),
    "created_at": ("Created", "បង្កើតនៅ"), "level": ("Level", "កម្រិត"), "time": ("Time", "ពេលវេលា"),
    "name": ("Name", "ឈ្មោះ"), "component": ("Component", "សមាសភាគ"), "installed": ("Installed", "បានដំឡើង"),
    "size": ("Size", "ទំហំ"), "revision": ("Revision", "កំណែ"), "approval": ("Approval", "ការអនុម័ត"),
    "approved": ("Approved", "បានអនុម័ត"), "unapproved": ("Not approved", "មិនទាន់អនុម័ត"),
    "license": ("License", "អាជ្ញាប័ណ្ណ"), "records": ("Records", "ចំនួនកំណត់ត្រា"), "kind": ("Kind", "ប្រភេទទិន្នន័យ"),
    "zh": ("Chinese", "ភាសាចិន"), "km": ("Khmer", "ភាសាខ្មែរ"), "source": ("Source", "ប្រភព"),
    "speaker_name": ("Speaker", "អ្នកនិយាយ"), "score": ("Score", "ពិន្ទុ"), "issues": ("Issues", "បញ្ហា"),
    "start_time": ("Start (s)", "ចាប់ផ្តើម (វិ)"), "end_time": ("End (s)", "បញ្ចប់ (វិ)"), "flags": ("Flags", "សញ្ញាព្រមាន"),
    "path": ("File", "ឯកសារ"), "modified": ("Modified", "កែប្រែនៅ"), "folder": ("Folder", "ថត"),
    "voice_profile": ("Voice", "សំឡេង"), "speed": ("Speed", "ល្បឿន"), "gain_db": ("Gain (dB)", "កម្រិតសំឡេង (dB)"),
    "report_id": ("Report", "របាយការណ៍"), "model_id": ("Model", "ម៉ូដែល"), "scope": ("Scope", "វិសាលភាព"),
    "final_score": ("Final score", "ពិន្ទុសរុប"), "passed": ("Passed", "ជាប់"), "run": ("Training run", "វគ្គបណ្តុះបណ្តាល"),
    "operation": ("Operation", "ប្រតិបត្តិការ"), "key": ("Item", "ធាតុ"), "value": ("Value", "តម្លៃ"),
    "step": ("Step", "ជំហាន"), "epoch": ("Epoch", "វគ្គ (epoch)"), "loss": ("Loss", "Loss"), "chrf": ("chrF", "chrF"),
    # dashboard
    "health": ("Service", "សេវាកម្ម"), "api_ok": ("API is running", "API កំពុងដំណើរការ"),
    "api_down": ("Cannot reach the API", "មិនអាចភ្ជាប់ទៅ API បានទេ"),
    "worker_up": ("Worker is running", "Worker កំពុងដំណើរការ"),
    "worker_down": ("Worker is not running: jobs stay queued", "Worker មិនដំណើរការ៖ ការងារនឹងនៅក្នុងជួរ"),
    "hardware": ("Hardware", "ផ្នែករឹង"), "usage": ("Live usage", "ការប្រើប្រាស់បច្ចុប្បន្ន"), "cpu": ("CPU", "CPU"),
    "ram": ("RAM", "RAM"), "disk": ("Disk", "ថាស"), "gpu": ("GPU", "GPU"), "no_gpu": ("No NVIDIA GPU detected", "រកមិនឃើញ NVIDIA GPU ទេ"),
    # models
    "download": ("Download", "ទាញយក"), "verify": ("Verify", "ផ្ទៀងផ្ទាត់"), "delete": ("Delete", "លុប"),
    "rollback": ("Roll back", "ត្រឡប់ទៅកំណែមុន"), "export_package": ("Export package", "នាំចេញកញ្ចប់"),
    "confirm_delete": ("Delete model {name} and every installed revision? This cannot be undone.",
                       "លុបម៉ូដែល {name} និងកំណែដែលបានដំឡើងទាំងអស់មែនទេ? មិនអាចត្រឡប់វិញបានទេ។"),
    "verify_ok": ("All {files} files match their checksums", "ឯកសារទាំង {files} ត្រូវនឹង checksum"),
    "verify_bad": ("Changed or missing files: {files}", "ឯកសារបានផ្លាស់ប្តូរ ឬបាត់៖ {files}"),
    # datasets
    "import": ("Import", "នាំចូល"), "review": ("Review", "ពិនិត្យ"), "clean": ("Clean", "សម្អាត"),
    "validate": ("Validate", "ត្រួតពិនិត្យ"), "statistics": ("Statistics", "ស្ថិតិ"),
    "create_version": ("Create version", "បង្កើតកំណែ"), "export": ("Export", "នាំចេញ"),
    "download_source": ("Download a public source", "ទាញយកប្រភពសាធារណៈ"),
    "dataset": ("Dataset", "សំណុំទិន្នន័យ"), "file": ("Data file", "ឯកសារទិន្នន័យ"),
    "km_file": ("Khmer file (paired files only)", "ឯកសារខ្មែរ (សម្រាប់ឯកសារជាគូ)"),
    "consent": ("Consent reference", "ឯកសារយល់ព្រម"), "reviewer": ("Reviewer name", "ឈ្មោះអ្នកពិនិត្យ"),
    "approve": ("Approve", "អនុម័ត"), "reject": ("Reject", "បដិសេធ"), "source_id": ("Source", "ប្រភព"),
    "version": ("Version", "កំណែ"), "format": ("Format", "ទ្រង់ទ្រាយ"),
    # training / optimization
    "new_run": ("New training or distillation", "ការបណ្តុះបណ្តាល ឬចម្រាញ់ថ្មី"),
    "metrics": ("Metrics and checkpoints", "រង្វាស់ និង checkpoint"), "method": ("Method", "វិធីសាស្ត្រ"),
    "base_model": ("Base model", "ម៉ូដែលគោល"), "teacher_model": ("Teacher model", "ម៉ូដែលគ្រូ"),
    "student_model": ("Student model", "ម៉ូដែលសិស្ស"), "register_as": ("Register result as", "ចុះឈ្មោះលទ្ធផលជា"),
    "epochs": ("Epochs", "ចំនួន epoch"), "batch_size": ("Batch size", "ទំហំ batch"),
    "no_metrics": ("No metrics recorded yet.", "មិនទាន់មានរង្វាស់ទេ។"), "model": ("Model", "ម៉ូដែល"),
    "samples": ("Samples", "ចំនួនគំរូ"), "max_chrf_drop": ("Allowed chrF drop", "ការធ្លាក់ chrF ដែលអនុញ្ញាត"),
    "accept_unverified": ("Register even without a quality measurement", "ចុះឈ្មោះ ទោះគ្មានការវាស់គុណភាព"),
    "reports_list": ("Optimization reports", "របាយការណ៍បង្រួម"),
    # tests
    "text": ("Text (one line per sentence)", "អត្ថបទ (មួយបន្ទាត់ក្នុងមួយប្រយោគ)"),
    "compare_models": ("Models to compare", "ម៉ូដែលដែលត្រូវប្រៀបធៀប"),
    "glossary": ("Glossary (Chinese=Khmer, one per line)", "សទ្ទានុក្រម (ចិន=ខ្មែរ មួយបន្ទាត់ម្តង)"),
    "num_beams": ("Beam size", "Beam size"), "profile": ("Hardware profile", "ទម្រង់ផ្នែករឹង"),
    "semitones": ("Pitch (semitones)", "កម្ពស់សំឡេង (semitone)"), "input": ("Input file", "ឯកសារបញ្ចូល"),
    "num_speakers": ("Number of speakers", "ចំនួនអ្នកនិយាយ"), "repeats": ("Repeats", "ចំនួនដងសាកល្បង"),
    "threads": ("Threads", "Threads"), "bench_models": ("Models (none checked = all installed)", "ម៉ូដែល (មិនធីក = ទាំងអស់ដែលបានដំឡើង)"),
    "glossary_bad": ("Glossary lines must look like Chinese=Khmer", "បន្ទាត់សទ្ទានុក្រមត្រូវមានទម្រង់ ចិន=ខ្មែរ"),
    # movie
    "mode": ("Mode", "របៀប"), "subtitles": ("Subtitle file (optional)", "ឯកសារអក្សររត់ (ស្រេចចិត្ត)"),
    "segments": ("Segments", "ឃ្លាសន្ទនា"), "speakers": ("Speakers", "អ្នកនិយាយ"),
    "quality": ("Quality report", "របាយការណ៍គុណភាព"), "retry_segments": ("Retry selected segments", "ដំណើរការឃ្លាដែលបានជ្រើសឡើងវិញ"),
    "apply_edits": ("Re-run with my edits", "ដំណើរការឡើងវិញដោយប្រើការកែរបស់ខ្ញុំ"),
    "merge": ("Merge selected speaker into", "បញ្ចូលអ្នកនិយាយដែលបានជ្រើសទៅក្នុង"),
    "edit_hint": ("Double-click Chinese, Khmer or speaker to correct it.", "ចុចពីរដងលើភាសាចិន ខ្មែរ ឬអ្នកនិយាយ ដើម្បីកែ។"),
    "pick_job": ("Select a movie run above.", "សូមជ្រើសរើសការសាកល្បងភាពយន្តខាងលើ។"),
    # evaluation
    "run_eval": ("Run automatic evaluation", "ដំណើរការវាយតម្លៃស្វ័យប្រវត្តិ"),
    "automatic": ("Automatic metrics (computed by software)", "រង្វាស់ស្វ័យប្រវត្តិ (គណនាដោយកម្មវិធី)"),
    "human": ("Human ratings (entered by people)", "ការវាយតម្លៃដោយមនុស្ស (បញ្ចូលដោយមនុស្ស)"),
    "submit_ratings": ("Submit ratings", "បញ្ជូនពិន្ទុ"), "approve_model": ("Approve model", "អនុម័តម៉ូដែល"),
    "reviewed": ("Human reviewed", "បានពិនិត្យដោយមនុស្ស"),
    "comment": ("Comment", "មតិយោបល់"), "not_rated": ("not rated", "មិនទាន់វាយ"),
    "split": ("Split", "ផ្នែកទិន្នន័យ"), "translation_quality": ("Translation accuracy", "ភាពត្រឹមត្រូវនៃការបកប្រែ"),
    "natural_khmer": ("Natural Khmer", "ភាសាខ្មែរធម្មជាតិ"), "voice_naturalness": ("Natural voice", "សំឡេងធម្មជាតិ"),
    "pronunciation": ("Pronunciation", "ការបញ្ចេញសំឡេង"), "context": ("Context", "បរិបទ"), "emotion": ("Emotion", "អារម្មណ៍"),
    "speaker_consistency": ("Speaker consistency", "ភាពស៊ីសង្វាក់នៃអ្នកនិយាយ"), "sync": ("Timing sync", "ភាពត្រូវគ្នានៃពេលវេលា"),
    "background": ("Background audio", "សំឡេងផ្ទៃខាងក្រោយ"),
    # settings
    "language": ("Language", "ភាសា"), "api_url": ("API address", "អាសយដ្ឋាន API"), "api_token": ("API token (not stored)", "API token (មិនរក្សាទុក)"),
    "download_folder": ("Save downloads to", "ថតរក្សាទុកឯកសារ"),
}


def set_language(code: str) -> None:
    global _current
    _current = code if code in LANGUAGES else "en"


def language() -> str:
    return _current


def tr(key: str, **values) -> str:
    pair = TEXT.get(key)
    text = pair[_current == "km"] if pair else key.replace("_", " ").capitalize()
    return text.format(**values) if values else text
