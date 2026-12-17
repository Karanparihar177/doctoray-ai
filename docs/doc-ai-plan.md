# Doctoray AI POC

## Proposed AI Capabilities and Cost Estimation

## 1. Overview

This document outlines two AI-powered capabilities proposed for
Doctoray:

1.  **AI Consultation Summary and Medical Notes Generator**
2.  **AI Medical Information Extraction and Summarization**

The POC will use Python-based AI services and third-party speech-to-text
and large language model (LLM) APIs. It will integrate with Doctoray's
existing backend, application workflows, database, and private AWS S3
storage.

The existing Node.js backend will continue to manage authentication,
authorization, appointment and patient context, business logic, and data
access. Python services will handle AI-specific processing through
authenticated APIs.

## 2. Proposed Architecture

  -----------------------------------------------------------------------
  Component                           Responsibility / Technology
  ----------------------------------- -----------------------------------
  Doctoray applications               Doctor-facing review of
                                      AI-generated notes and summaries;
                                      patient medical-document uploads

  Existing backend                    Authentication, authorization,
                                      appointment and patient context,
                                      business logic, secure integration

  AI service layer                    Python and FastAPI

  Audio processing                    FFmpeg for audio extraction and
                                      Opus encoding

  Speech recognition                  Deepgram Nova-3

  Language model                      Gemini 3.5 Flash-Lite

  Output validation                   Python and Pydantic

  Storage                             Private AWS S3 and existing
                                      Doctoray database
  -----------------------------------------------------------------------

**Architecture principle:** Python provides reusable AI processing
services, while the existing Node.js backend remains responsible for
Doctoray application workflows, authentication, authorization, and data
access.

## 3. Feature 1 --- AI Consultation Summary and Medical Notes

### Objective

Generate structured consultation notes from recorded doctor-patient
consultations. AI-generated notes will be presented as a draft for the
doctor to review, edit, and confirm.

### Processing Flow

1.  Retrieve the recording associated with the correct consultation
    through authorized backend access.
2.  Use FFmpeg to extract audio from the video recording.
3.  Convert the extracted audio to Opus format.
4.  Validate the audio before transcription.
5.  Submit the audio to Deepgram Nova-3 for speech-to-text
    transcription.
6.  Retain the transcript and any available language information.
7.  Send the transcript, relevant context, and structured instructions
    to Gemini 3.5 Flash-Lite.
8.  Generate structured consultation notes and validate the response
    using Pydantic.
9.  Identify missing or ambiguous information rather than filling gaps
    with assumptions.
10. Save the draft against the relevant consultation and display it in
    the doctor-facing website.
11. Allow the doctor to review, edit, confirm, or discard the generated
    draft.
12. Save the final notes only after explicit doctor confirmation.

### Suggested Consultation Note Fields

-   Consultation title and reason
-   Patient-reported symptoms
-   Symptoms discussed during the consultation
-   Relevant observations
-   Doctor's assessment
-   Treatment or medication discussed
-   Follow-up instructions
-   Pending actions and remarks

### Important Considerations

-   Distinguish between statements made by the patient and statements
    made by the doctor.
-   Do not invent diagnoses, medication instructions, assessments, or
    follow-up actions.
-   Identify unclear or missing information for doctor review.
-   AI-generated notes remain drafts until the doctor confirms them.

## 4. Feature 2 --- AI Medical Information Extraction and Summarization

### Objective

Allow patients to upload medical documents to their Doctoray profiles.
The AI service will process supported documents, extract relevant
medical information, and generate a structured summary that doctors can
review before or during a consultation.

Original reports remain securely stored in AWS S3. Doctors can view the
AI-generated summary and access or request the original report whenever
they need to verify information during a consultation.

### Document Upload and Processing Flow

1.  Patients upload medical reports through their Doctoray profile.
2.  Supported uploads should be in image or PDF format, or another
    document format already accepted by Doctoray.
3.  Store original documents securely in AWS S3 and associate them with
    the patient's profile.
4.  The existing backend validates the upload and passes the document
    reference to the Python AI service.
5.  The AI service securely retrieves and processes the document.
6.  Gemini 3.5 Flash-Lite extracts relevant medical information and
    generates a structured summary.
7.  Validate the extracted information and generated response.
8.  Save the summary against the patient's profile.
9.  Display the AI-generated summary in the doctor-facing website.
10. Allow doctors to access or request the original medical report
    during consultation whenever required.

### Information to Be Extracted

-   Document title and date
-   Document type
-   Important medical findings
-   Test results and values
-   Abnormal values, where explicitly indicated in the report
-   Diagnoses or medical conditions explicitly mentioned
-   Medication and treatment information
-   Doctor's remarks
-   Concise AI-generated medical summary

### Document Processing Scope and Limitations

-   AI processing focuses on extracting readable information from
    uploaded documents.
-   The initial POC is not intended to interpret medical images such as
    CT scans, MRI scans, X-rays, or other visual diagnostic scans.
-   If a document requires visual medical interpretation or its contents
    cannot be reliably read, it should be flagged for doctor review
    rather than generating an unreliable summary.
-   The original report remains available so doctors can verify the
    extracted information.

### Doctor-Facing Experience

-   Doctors can access uploaded documents from the patient's profile.
-   The AI-generated summary can be displayed alongside the original
    document.
-   Doctors can quickly review extracted findings and relevant
    information.
-   Doctors can open or request the original report whenever detailed
    verification is required.
-   Multiple reports can be organized and accessed through the same
    patient profile.

### Guardrails

-   Extract information only from the uploaded document.
-   Do not invent diagnoses, findings, or clinical conclusions.
-   Preserve reported values, units, and reference ranges.
-   Do not classify a result as abnormal unless the source document
    supports that classification.
-   Keep the original document available for verification.
-   Treat the AI summary as an aid, not a replacement for clinical
    assessment.

## 5. LLM and AI Service Utilization

  -----------------------------------------------------------------------
  Processing area         Technology              Purpose
  ----------------------- ----------------------- -----------------------
  Video-to-audio          FFmpeg                  Extract audio from
                                                  consultation recordings

  Audio encoding          Opus                    Produce a compact audio
                                                  file suitable for
                                                  transcription

  Audio-to-text           Deepgram Nova-3         Transcribe consultation
                                                  audio

  Transcript-to-notes     Gemini 3.5 Flash-Lite   Generate structured
                                                  consultation notes

  Medical document        Gemini 3.5 Flash-Lite   Extract medical
  extraction                                      information and
                                                  generate document
                                                  summaries

  Output validation       Python and Pydantic     Validate structured AI
                                                  responses
  -----------------------------------------------------------------------

### 5.1 Audio Format --- Opus

Opus is an efficient audio codec that can provide suitable speech
quality at relatively low bitrates.

For illustration, a 100 MB MP4 recording may produce approximately 8--10
MB of extracted Opus audio for a 10-minute recording when encoded using
an appropriate bitrate.

> **Illustrative encoding estimate:** The 8--10 MB figure is not
> guaranteed. Actual audio size depends on recording duration, bitrate,
> channel count, and audio-quality settings. The size of the original
> MP4 alone does not determine the extracted audio size.

Using Opus can reduce the amount of data transferred to the
transcription service and the temporary storage required during
processing.

### 5.2 Deepgram Nova-3 --- Speech-to-Text

Deepgram Nova-3 will convert consultation audio into text. A
multilingual pricing assumption is used for the estimate because
consultations may include mixed languages, including English and Arabic.

Deepgram transcription pricing is estimated based on audio duration, not
compressed audio file size. For example, a 10-minute recording is billed
as 10 minutes of audio whether the compressed file is 5 MB or 10 MB,
assuming the same model and configuration.

**Pricing assumption:** approximately **\$0.0058 per audio minute**.

### 5.3 Gemini 3.5 Flash-Lite --- LLM Agent

Gemini 3.5 Flash-Lite will be used for both AI features:

-   **Consultation Summary:** Processes the transcript generated by
    Deepgram and prepares structured consultation notes.
-   **Medical Information Extraction:** Processes uploaded medical
    documents and extracts relevant medical information into a
    structured summary.

LLM usage is calculated using tokens:

-   **Input tokens:** Content sent to the model, including instructions,
    prompts, consultation transcripts, document text, and additional
    context.
-   **Output tokens:** Content generated by the model, including
    summaries, extracted information, and structured responses.

Both input and output tokens are billed separately. The total cost
depends on the number of tokens processed and generated.

### 5.4 How Token Calculation Works

A token is a small unit of text processed by an LLM. It can represent a
complete word, part of a word, punctuation, or a combination of
characters. A token is not necessarily equal to one word.

For example, the sentence:

> The patient has a headache and mild fever.

Could be broken into tokens approximately as follows:

`The` \| `patient` \| `has` \| `a` \| `headache` \| `and` \| `mild` \|
`fever` \| `.`

This is an illustrative breakdown of approximately 9 tokens. Exact
tokenization depends on the model's tokenizer.

**Example token usage for consultation summarization:**

  ------------------------------------------------------------------------
  Processing stage      Example content                 Approximate tokens
  --------------------- --------------------- ----------------------------
  System instructions   Instructions for                             1,000
                        generating medical    
                        notes                 

  Consultation          Extracted                                    7,000
  transcript            consultation          
                        conversation          

  Additional context    Appointment details                          2,000
                        and formatting        
                        instructions          

  **Total input**       Content sent to                         **10,000**
                        Gemini                

  Generated response    Structured                        **1,000 output**
                        consultation summary  
  ------------------------------------------------------------------------

These figures are assumptions for cost estimation. Actual token
consumption depends on transcript length, document content, prompts,
context, and generated response size.

### 5.5 Common AI Service Cost Assumptions

  Service                                   Pricing assumption
  ------------------------------ -----------------------------
  Deepgram Nova-3 Multilingual       \$0.0058 per audio minute
  Gemini input                     \$0.30 per 1 million tokens
  Gemini output                    \$2.50 per 1 million tokens

### 5.6 Estimated Cost --- Feature 1: AI Consultation Summary

**Assumptions:** - Audio duration: 10 minutes - Deepgram Nova-3
multilingual transcription - Gemini input: 10,000 tokens - Gemini
output: 1,000 tokens

  Processing               Calculation                     Estimated cost
  ------------------------ ----------------------------- ----------------
  Deepgram transcription   10 × \$0.0058                        \$0.05800
  Gemini input             10,000 × \$0.30 / 1,000,000          \$0.00300
  Gemini output            1,000 × \$2.50 / 1,000,000           \$0.00250
  **Total**                                                 **\$0.06350**

**Estimated cost per 10-minute consultation: \$0.0635** (approximately
6.35 US cents).

### 5.7 Estimated Cost --- Feature 2: AI Medical Information Extraction

**Assumptions:** - One uploaded medical document - Gemini input: 10,000
tokens - Gemini output: 1,000 tokens - No Deepgram transcription
required

  Processing      Calculation                     Estimated cost
  --------------- ----------------------------- ----------------
  Gemini input    10,000 × \$0.30 / 1,000,000          \$0.00300
  Gemini output   1,000 × \$2.50 / 1,000,000           \$0.00250
  **Total**                                        **\$0.00550**

**Estimated cost per medical document: \$0.0055** (approximately 0.55 US
cents).

### Cost Estimation Notes

-   These are indicative estimates based on the stated provider pricing
    assumptions.
-   Actual LLM usage varies depending on document size, transcript
    length, instructions, and response size.
-   Medical document processing may require additional preprocessing or
    OCR depending on the uploaded file.
-   Consultation costs include transcription and LLM processing, while
    medical document costs include LLM processing only.
-   AWS storage, infrastructure, taxes, and other operational expenses
    are excluded.
-   Provider prices and model availability should be reconfirmed before
    production usage.

## 6. Testing, Security, and Validation

-   Test representative consultation recordings and supported medical
    documents.
-   Evaluate transcription quality across mixed languages, accents, and
    medical terminology.
-   Compare generated consultation notes against the original
    transcript.
-   Verify extracted medical information against the source document.
-   Confirm that the AI does not invent missing findings or clinical
    information.
-   Verify that recordings and documents are associated with the correct
    patient and consultation.
-   Validate supported formats and handling of unreadable or unsupported
    documents.
-   Test processing failures, retries, and duplicate requests.
-   Keep S3 objects private and restrict access through authorized
    backend flows.
-   Store API credentials and secrets securely on the server side.
-   Review patient consent, provider data-retention terms, processing
    locations, and applicable privacy requirements.
-   Avoid logging sensitive medical content unnecessarily and define
    appropriate retention and cleanup policies.
-   Measure processing time, API usage, and actual cost per request.

## 7. Key Risks and Mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Mixed-language transcription errors Test representative recordings and
                                      require doctor review of generated
                                      notes

  Incorrect patient or appointment    Perform server-side ownership and
  association                         association checks

  Unsupported or invented clinical    Use structured output, validation,
  details                             and explicit instructions not to
                                      infer missing information

  Incorrect document extraction       Preserve the original report and
                                      allow doctor verification

  Unsupported medical-image           Restrict the initial scope and flag
  interpretation                      documents requiring visual
                                      diagnostic interpretation

  Poor-quality or unreadable uploads  Validate readability and request a
                                      clearer document when needed

  Unauthorized access to recordings   Use private S3 storage and
  or documents                        authenticated, authorized access

  Long processing times or provider   Use background processing, status
  failures                            tracking, and controlled retries

  Sensitive information shared with   Review consent, provider terms,
  external providers                  data retention, processing
                                      location, and privacy requirements
  -----------------------------------------------------------------------

## 8. Expected Outcome and Real-World Benefits for Doctoray

The POC will introduce two AI-powered capabilities into Doctoray:

1.  **AI Consultation Summary and Medical Notes:** Converts consultation
    recordings into structured draft notes that doctors can review,
    edit, and confirm.
2.  **AI Medical Information Extraction and Summarization:** Processes
    patients' uploaded medical documents and makes key information
    available through their profiles, while retaining access to the
    original reports.

### Benefits for Doctors

-   Quickly understand a patient's medical history before consultation.
-   Reduce time spent reviewing lengthy medical reports.
-   Access important findings and test results through concise
    summaries.
-   Reduce manual consultation documentation.
-   Refer to original medical reports whenever detailed verification is
    required.

### Benefits for Patients

-   Maintain medical documents in one place within their Doctoray
    profile.
-   Avoid repeatedly sharing the same reports.
-   Make relevant medical information easier for doctors to access.

### Benefits for the Doctoray Platform

-   Improve the doctor and patient experience.
-   Make patient medical records more organized and accessible.
-   Reduce manual documentation and information-review effort.
-   Introduce reusable AI capabilities for future platform enhancements.

**Core principle:** AI-generated notes and medical summaries are
intended to assist doctors. Doctors remain responsible for reviewing the
information, verifying original reports, and making all clinical
decisions.

## 9. Recommended AI Enhancements for Doctoray

In addition to the two AI capabilities included in the current POC, the following enhancements are recommended for future consideration. These features can build on the same AI service layer and existing Doctoray workflows.

### 9.1 AI Symptom Assessment and Doctor Recommendation

**Objective**

Help patients describe their health concerns, collect structured symptom information, and identify suitable doctors based on their reported symptoms.

**Key Functionalities**

- **Symptom Collection:** Patients describe their symptoms using text or voice.
- **Interactive Assessment:** AI asks relevant questions about symptom duration, severity, frequency, and associated symptoms.
- **Symptom Summarization:** Converts patient responses into a structured symptom summary.
- **Specialty Recommendation:** Suggests relevant medical specialties based on the reported symptoms.
- **Doctor Recommendation:** Recommends suitable doctors based on specialty, availability, language, and patient preferences.
- **Appointment Preparation:** Shares the collected symptom summary with the selected doctor before consultation.

**Expected Outcome**

Patients receive guided assistance in communicating their health concerns and finding suitable doctors. Doctors receive structured symptom information before consultations.

### 9.2 AI Pre-Consultation Summary and Medical History

**Objective**

Provide doctors with a consolidated overview of a patient's medical history and relevant information before starting a consultation.

**Key Functionalities**

- **Medical History Summary:** Consolidates available patient medical history, documented conditions, allergies, and medication information.
- **Medical Document Summary:** Extracts important information from patient-uploaded medical reports.
- **Previous Consultation Summary:** Summarizes previous consultations, doctor notes, treatments, and follow-up instructions.
- **Medical History Timeline:** Organizes relevant medical information chronologically.
- **Pre-Consultation Brief:** Generates a consolidated patient summary before the scheduled consultation.
- **AI-powered Patient Queries:** Allows doctors to ask questions about available patient records and retrieve relevant information.

**Expected Outcome**

Doctors can understand a patient's medical background before consultation without manually reviewing multiple records. This improves consultation preparation and makes relevant patient information easier to access.

### How These Enhancements Connect

The two enhancements can work together as part of the patient appointment journey:

1. During appointment discovery or booking, the patient uses the AI Symptom Assessment Assistant to describe their concerns.
2. The assistant collects and structures the symptom information and recommends suitable specialties and doctors.
3. Once an appointment is booked, the collected symptom summary becomes part of the patient's appointment context.
4. Before the consultation, the AI Pre-Consultation Summary service combines the symptom information with available medical history, uploaded report summaries, and previous consultation records.
5. The doctor reviews the consolidated brief and can access the original records whenever required.

**Important consideration:** These are recommended future enhancements and are not part of the two-feature implementation scope or cost estimates defined in the current POC. Symptom and specialty recommendations should support patient navigation, not provide a diagnosis. Doctors remain responsible for clinical assessment and decisions. Access to patient records must follow existing authorization and privacy controls.
