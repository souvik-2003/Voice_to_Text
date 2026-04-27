from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, 'Comprehensive Project Report | VoiceScribe AI Pipeline', 0, 0, 'C')
        self.ln(15)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, title, 0, 1, 'L', fill=1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        # Handle encoding to avoid latin-1 issues in fpdf 1.7
        encoded_body = body.replace('\\n', ' ').strip().encode('ascii', 'replace').decode('ascii')
        self.multi_cell(0, 6, encoded_body)
        self.ln(4)

def generate_report():
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # Title
    pdf.set_font('Arial', 'B', 22)
    pdf.cell(0, 20, 'VoiceScribe: Agentic AI Voice-to-Text Pipeline', 0, 1, 'C')
    pdf.set_font('Arial', 'I', 14)
    pdf.cell(0, 10, 'A Highly Descriptive Academic & Professional Project Report', 0, 1, 'C')
    pdf.ln(10)
    
    # Abstract
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Abstract', 0, 1, 'L')
    abstract_text = ("The rapid transition towards voice-driven digital economies necessitates transcription software capable of understanding complex human dialects, combating high-entropy background interference, and gracefully handling semantic ambiguities. The VoiceScribe AI Pipeline provides an enterprise-grade, localized solution. Built over a decoupled workflow utilizing LangGraph as its primary state machine, VoiceScribe processes raw audio via a custom non-stationary spectral gating noise-reduction algorithm. Cleaned data is transcribed using an accelerated OpenAI Whisper framework. The core innovation of the project manifests in its Indian Language processing layer: a customized dictionary registry traversing 22 localized dialects, paired with a semantic grammar engine. Anomalies, misspellings, and low-confidence phonetic mappings directly trigger a workflow interruption, delegating control to a human-in-the-loop UI constructed via Streamlit.\n\nKey metrics indicate structural advantages computationally by delegating inference models distinct from spell-correction validation sets. The final integration executes within an isolated Docker container overlay.")
    pdf.set_font('Arial', '', 11)
    pdf.multi_cell(0, 6, abstract_text.encode('ascii','replace').decode('ascii'))
    pdf.ln(10)
    
    # Content sections
    sections = [
        ("1. Introduction and Problem Statement", 
         "Most automated Speech-to-Text (STT) pipelines execute rigidly. Black-box APIs swallow audio and emit text, occasionally hallucinating when faced with high-decibel static or regional phonetic variations. In environments necessitating 99% accuracy (medical dictation, legal archiving, etc.), deterministic AI pipelines fail to account for semantic logic.\n\nThe primary objective of VoiceScribe is solving the deterministic flaw by injecting 'Agentic Governance'. By mapping processing cycles across a cyclical mathematical graph instead of a linear array, the system evaluates its own confidence metrics. If transcribed grammar contradicts syntactical logic, the system effectively 'freezes' its state and requests human interaction. This report evaluates the methodological blueprint of this system."),
         
        ("2. System Architecture & Tech Stack",
         "The architecture is heavily modular, splitting semantic domains across rigid directory boundaries. The Audio Engine utilizes librosa and noisereduce for high-speed Fast Fourier Transforms (FFT). The NLP Core utilizes faster-whisper (CTranslate2) for accelerated transformer inference in STT conversion. Grammar Validation is powered by language-tool-python combined with Levenshtein Distancing principles to evaluate raw string semantics. The Orchestration engine is fully controlled by LangGraph, converting sequential logic into cyclical state-checkpoints. Finally, Presentation uses Streamlit and Plotly to visualize node telemetry, expose clarification modals, and graph audio wave spectrums."),
         
        ("3. Detailed Implementation Methodology",
         "3.1 Audio Processing & Noise Subtraction\nMachine learning models degrade heavily when subjected to audio anomalies like wind or electronic hiss. The project utilizes a two-pass spectral gating module. The algorithm computes a spectrogram matrix (time vs. frequency), taking an initial segment of the audio deemed as 'silence' to formulate a noise profile. It then mathematically masks elements of the entire file's spectrogram falling beneath this profile's threshold, emitting a mathematically purified waveform.\n\n3.2 STT Inferencing via Faster-Whisper\nVanilla Whisper models invoke heavy VRAM taxation. VoiceScribe utilizes faster-whisper leveraging standard CTranslate2 bindings. The transcription Node maps not only the final text block but extrapolates the tensor confidence value per word. These floats inform the system's threshold flagger. Any word under 0.70 confidence receives a metadata boolean flag.\n\n3.3 Localized Indian Language Matrices (22 Dialects)\nGlobal STT models historically misrepresent Indian vocabulary. The project required the manual construction of localized vocabularies. This component instantiates hardcoded word banks across 22 official subsets including: Hindi, Tamil, Telugu, Kannada, Malayalam, Odia, Assamese, Punjabi, Bengali, Gujarati, Marathi, Urdu, Nepali, and Sanskrit. When a transcript is identified traversing an Indian geographic locale, these sets are globally injected into the evaluation buffer.\n\n3.4 Heuristic Sequence Spell Correction\nOperating tandem to the vocabulary bank is the spell corrector. Transcribed words failing to match the standardized vocabulary trigger a rapid Levenshtein distance calculation. Common Whisper misinterpretations (e.g., phonetic splitting) are aggressively substituted into their grammatically correct equivalents seamlessly.\n\n3.5 NLP Sentential Grammar Flagging\nIndividual words may be spelled correctly, yet render zero logical context. The grammar checkout routes the transcript to LanguageTool. Syntactical redundancies, subject-verb disagreements, and phonetic homophones (there / their / they're) are calculated. If the engine determines syntax breakage, a boolean variable 'has_issues' cascades through the operational dict."),
         
        ("4. Control Flow and State Node Mechanics",
         "Traditional execution arrays cannot handle external hardware interruptions elegantly. The most technically complex aspect of this project is the LangGraph integration. VoiceScribe utilizes a generic TypedDict representing VoiceToTextState passed immutably across isolated functional Nodes.\n\nIf the 'has_issues' parameter resolves to True post-grammar checking, the LangGraph compilation specifically triggers a pre-interrupt condition. To prevent infinite loops or process death, LangGraph checkpoints the binary payload representing the python dictionary implicitly into a MemorySaver thread, freezing execution.\n\nParallelly, Streamlit actively pings the graph's threaded state. Recognizing the freeze, Streamlit exposes a clarfication textbox to the presentation user. Human validation writes directly over the erroneous state nodes, prompting LangGraph to thaw execution and re-enter the cycle validating the new human-injected phrase."),
         
        ("5. Data Telemetry & UI Mapping",
         "Visual feedback prevents AI Blindness. In the frontend presentation layer, users are greeted with interactive analytical tools. Plotly algorithms dynamically construct waveform topologies utilizing array magnitudes extrapolated by Librosa. The dashboard directly visualizes a split-screen configuration allowing auditors to see algorithmic noise degradation alongside the final processed string."),
         
        ("6. Conclusion",
         "VoiceScribe culminates as a definitive proof-of-concept into what production-level, resilient Machine Learning application design embodies. By effectively segmenting audio manipulation mathematics away from the semantic evaluations of string arrays, the architecture safeguards stability. Orchestrating the system not as a single script, but as a cyclically monitored decision graph using LangGraph natively empowers autonomous AI error handling. Finally, aggressively mapping geographical vernacular across customized data dictionaries proves inherently superior to out-of-the-box transformer operations alone. The system stands fully scaled, containerized, and prepared for high-volume audio ingestion deployments.")
    ]
    
    for title, body in sections:
        pdf.chapter_title(title)
        pdf.chapter_body(body)
        
    pdf.output('Comprehensive_Project_Report.pdf')
    print("Report written successfully to Comprehensive_Project_Report.pdf.")

if __name__ == '__main__':
    generate_report()
