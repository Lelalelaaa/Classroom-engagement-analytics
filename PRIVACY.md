# Privacy Policy & Architecture

ReLi is designed as a **privacy-preserving classroom engagement analytics system**. This document details our privacy principles, technical safeguards, and how we honor student and teacher data rights.

## Table of Contents

1. [Privacy Philosophy](#privacy-philosophy)
2. [Privacy by Design](#privacy-by-design)
3. [Scope: Gaze Only](#scope-gaze-only)
4. [The Privacy Boundary](#the-privacy-boundary)
5. [Data Collection](#data-collection)
6. [Data Processing](#data-processing)
7. [User States & Unknowns](#user-states--unknowns)
8. [No Persistent Identification](#no-persistent-identification)
9. [Instant Deletion Policy](#instant-deletion-policy)
10. [User Consent & Trust](#user-consent--trust)
11. [Empirical Validation](#empirical-validation)
12. [Transparency & Disclosure](#transparency--disclosure)
13. [Technical Safeguards](#technical-safeguards)
14. [Compliance Considerations](#compliance-considerations)

---

## Privacy Philosophy

ReLi operates on the principle that **engagement analytics should serve educational trust, not surveillance**. 

Our core commitment: Collect the minimum information needed to measure where students are looking, process it instantly in memory, and discard it immediately. No facial storage. No behavioral profiles. No persistent student identifiers in analytics data.

This design reflects feedback from 123 participants (71 students, 52 teachers) who validated that:
- **92.9% of respondents want instant in-memory deletion** of video frames
- **92.9% want occluded or undetectable faces marked "unknown"** rather than scored as disengaged
- **75% of students confirm** teachers already read attention from head orientation

We build the system teachers already observe, without creating a surveillance record.

---

## Privacy by Design

Privacy is not added as a feature—it is embedded in the architecture:

### 1. **Minimal Data Collection**
Only collect camera input. No microphones. No biometric identifiers beyond face detection (which is immediately discarded after processing).

### 2. **Instant Processing**
Frames are processed on-demand and never stored in persistent form. Only statistical aggregates leave the processing layer.

### 3. **Aggregate-Only Persistence**
The database stores only:
- Aggregated engagement metrics (class-level percentages and rolling averages)
- Geometry-only per-face data for real-time visualization (bounding box, head pose, gaze direction)
- **No student names. No identifiers. No linkage between faces and students.**

### 4. **Transparent Processing**
All visual data consumed by the system is accounted for. When a face cannot be processed (occluded, out-of-frame, or undetectable), it is marked `unknown` and excluded from engagement scoring.

### 5. **User Control**
Students and teachers can opt out at any time, and no penalties apply. Sessions can be stopped mid-session.

---

## Scope: Gaze Only

**Historical context:** Early versions of ReLi included emotion detection and yawn recognition. Both have been removed.

**Why:** 
- Emotion labels require subjective interpretation and can embed cultural bias.
- Yawn detection as a signal for engagement is unreliable and invasive.
- Student and teacher feedback converged on **gaze (head orientation) as the trusted signal** for engagement.

**Current scope:**
Engagement is defined as **where a student is looking**, measured as head pose relative to that student's own calibrated "looking at the board" reference.

This is what teachers already observe in real-time. We simply quantify it.

---

## The Privacy Boundary

The system enforces a hard privacy boundary:

```
Camera Input (full-resolution JPEG frames)
         ↓
[video_receiver.py] — WebSocket ingestion
         ↓
[frame_distributor.py] ← ← ← PRIVACY BOUNDARY STARTS HERE
         ↓
On-device processing (YuNet, MediaPipe, gaze ONNX)
         ↓
aggregate_class_metrics() — extracts geometry only
         ↓
[PRIVACY BOUNDARY ENDS HERE] ← ← ← Only aggregates leave the processing layer
         ↓
Redis + Database (geometry + engagement metrics, no frames)
         ↓
Dashboard WebSocket (normalized bboxes, gaze arrows, percentages)
```

### Privacy Invariant (Enforced)

**Frames live only as numpy arrays in RAM and are `del`'d after processing.** Only the aggregated metrics dict crosses to Redis/DB.

Per-face data that *does* leave the processing layer is **geometry-only**:
- Normalized bounding box (no absolute pixel coordinates)
- Head pose (yaw/pitch angles)
- Gaze direction (for overlay visualization)

**No student identifiers. No raw facial features. No biometric templates.**

---

## Data Collection

### What We Collect

**During a session:**
- Camera frames at 2 FPS, full resolution, JPEG quality 0.8
- Timestamp of each frame
- Session ID (internally generated, not linked to student names)
- Aggregated class metrics (engagement percentages, coverage)

**During calibration (per-student):**
- 5-second video of the student's face as they look at the board
- Used to establish a baseline head pose for that student
- **Deleted immediately after the calibration model is trained** (stored transiently in memory only)

### What We Do NOT Collect

- Student names or identifiers
- Facial images (beyond transient in-memory processing)
- Behavioral history
- Eye-tracking data (iris position; head pose only)
- Audio or speech
- Emotion labels (removed in gaze-only redesign)
- Biometric templates
- Permanent device identifiers

### Data Minimization

The gaze refresh budget (e.g., 5 faces per frame for a 40-student class) ensures that **per-frame computational cost remains flat as class size grows**. This is both a privacy and performance win: not every face is gaze-analyzed on every frame, reducing processing surface.

---

## Data Processing

### The Pipeline

```
YuNet (face detector, full frame)
    ↓
Tracker (per-face ID across frames, frame-to-frame only)
    ↓
Crop each detected face
    ↓
MediaPipe FaceLandmarker (landmarks only, discarded after pose calculation)
    ↓
Head pose extraction (4x4 transform matrix)
    ↓
Eye gaze ONNX (only for faces > MIN_FACE_PX_FOR_GAZE, round-robin budget)
    ↓
AttentionEngine (per-student state: on_task / desk_work / off_task / unknown)
    ↓
aggregate_class_metrics() (only percentages + rolling averages persist)
```

### Per-Frame Processing

1. **Detect** faces in the full frame (YuNet)
2. **Track** face identity frame-to-frame (transient tracking ID, not persistent)
3. **Extract** head pose and gaze (only what contributes to engagement state)
4. **Score** against the student's calibration baseline
5. **Classify** into `on_task`, `desk_work`, `off_task`, or `unknown`
6. **Aggregate** into class metrics
7. **Delete** all intermediate frame data

**No frame is written to disk. No facial data is logged.**

---

## User States & Unknowns

### Engagement States

Per student, at each processing interval:

| State | Meaning |
|-------|---------|
| `on_task` | Looking at the board or teacher |
| `desk_work` | Looking down (notebook, worksheet) — genuine engagement activity |
| `off_task` | Looking away from board/desk |
| `unknown` | Face not detected, too small, occluded, or processing failed |

### Handling Unknowns

**Critical privacy principle:** When a face cannot be reliably processed, it is marked `unknown` and **excluded from both numerator and denominator** in engagement scoring.

**Why:** Rather than guess (and potentially misclassify a student as disengaged when they were occluded), we report coverage honestly:

- Dashboard shows: "85% of class detected, of which 72% on-task"
- Not: "72% engagement" (which would score non-detected students as disengaged)

**Student and teacher validation:** 92.9% of respondents prefer occlusion handling this way. Students felt it was more fair; teachers found it more useful (they can see who was out of frame).

---

## No Persistent Identification

### Per-Session, No Cross-Session Linking

- Each session is assigned an internal UUID (e.g., `session_abc123`)
- Faces are tracked within the session by a transient tracker ID (valid only for that session)
- When the session ends, all per-face tracking is discarded
- Aggregated metrics are stored by session ID, not by student name

### No Biometric Templates

- Calibration generates a per-student head-pose baseline *during that session*
- The baseline is **never persisted** or re-used across sessions
- Each new session requires fresh calibration

### Database Invariant

The `aggregated_engagement_metrics` table stores:
- `session_id` (internal UUID)
- `timestamp`
- `on_task_ratio`, `desk_work_ratio`, `off_task_ratio`, `unknown_ratio` (percentages)
- `total_faces_detected`, `total_faces_processed` (for coverage)

**No column that links back to student identity.**

---

## Instant Deletion Policy

### Frames Are Deleted Immediately

Frames live as numpy arrays in active memory during processing. After aggregation:
1. The array is explicitly `del`'d
2. Reference counts drop to zero
3. Memory is reclaimed

**Frames are never:**
- Written to disk (except during debug mode, which is explicitly opt-in)
- Cached in Redis
- Logged to stdout
- Sent to external services

### Intermediate Data Is Ephemeral

- Facial landmarks (MediaPipe output) are computed and discarded
- Head-pose matrices are used to compute gaze and then freed
- Tracker state exists for the duration of one session only

### Calibration Video Is Transient

During the calibration step, students see a 5-second countdown. During that time:
1. Frames are captured in memory
2. A lightweight head-pose model is trained
3. The frames are deleted
4. Only the trained model (a small numpy array) persists for that session

**Calibration data is session-specific and never stored to disk.**

### Audit Compliance

If forensic analysis is required (e.g., to audit whether a deletion happened), the system's in-memory processing and explicit `del` statements serve as evidence. Code review of [video_receiver.py](backend/app/pipeline/video_receiver.py), [frame_distributor.py](backend/app/pipeline/frame_distributor.py), and [aggregate_class_metrics](backend/app/services/engagement_service.py) confirms deletion.

---

## User Consent & Trust

### Building Calibration Trust

The calibration step is not just technical—it is a **trust-building ritual**:

- Students see what the system is measuring: "Where are you looking?"
- The baseline is trained locally, in seconds, on their own data
- No external training. No global models applied to their face.
- **Validation:** 78.6% of survey respondents found calibration acceptable; 75% said it **builds trust**.

### Opt-Out & Withdrawal

- Students and teachers can opt out before a session starts
- A session can be stopped mid-way with no penalty
- Opting out does not affect grades or participation credit
- Withdrawal is logged but does not trigger forensic data recovery (frames are already gone)

### Transparent Dashboard

The dashboard is transparent about coverage:
- "Class is 85% detected" (explicitly shows who was outside the frame)
- Engagement percentages are calculated only from detected faces
- Teachers see blank space for unknown/undetectable students, not assumed disengagement

---

## Empirical Validation

All core privacy and design decisions are grounded in empirical research: a **123-participant survey (71 students, 52 teachers)** conducted at the end of Term III.

### Key Findings

#### Privacy Expectations
- **92.9%** want instant in-memory deletion of frames
- **92.9%** want occluded faces marked "unknown" (not scored as disengaged)
- **78.6%** find calibration acceptable
- **75%** said calibration builds trust

#### Engagement Signal Validation
- **75%** of students confirm teachers already use head orientation to read attention
- **3.74/5** rating: students agree they look at notebooks as often as the teacher during genuine engagement (validating the `desk_work` state)
- **57.7%** of teachers want real-time monitoring (live dashboard), not post-class reports

#### Design Implications
- Gaze (head orientation) emerged as the trusted signal; emotion and yawn detection were deprioritized
- The desk-work state (looking down) must be recognized as legitimate engagement
- Real-time feedback is essential for teacher trust
- Instant deletion is not just a privacy feature—it is a **trust reassurance**

---

## Transparency & Disclosure

### Information to Students

Before a session starts, students see:

> **"ReLi measures where you are looking to understand classroom engagement.**
> 
> - **We collect:** Camera video while this session is active
> - **We process:** Where you are looking (head orientation) only
> - **We keep:** Only class-level summaries (e.g., "70% looking at the board")
> - **We delete:** All video frames instantly after processing
> - **Your data:** Not shared with individual teachers—only class summaries
> - **You can:** Stop this session at any time without penalty"

### Information to Teachers

Dashboard interface includes:

- **"Coverage: 92% detected, 8% out-of-frame"** — transparency about unknowns
- **"Engagement: 72% on-task + desk work"** — only from detected students
- **"Privacy note: No identifiable student data is logged"** — repeated reminder

### Information to Institutional Administrators

Access is provided to:
- Aggregated session-level metrics (class summaries)
- Coverage statistics
- Timestamp logs
- **Never:** Per-student linkage, frame data, or calibration baselines

### Public Documentation

This PRIVACY.md is committed to the repository. Any deployment must include this file and link to it in the UI.

---

## Technical Safeguards

### Code-Level Enforcement

#### video_receiver.py
- Receives WebSocket video streams
- Immediately passes frames to `FrameDistributor.process_frame()`
- Does not log frame metadata
- Does not cache or buffer frames

#### frame_distributor.py
- **Central processing hub**
- Ingests frames as numpy arrays
- Runs detection → tracking → pose → gaze pipeline
- Explicitly deletes frame arrays after aggregation: `del frame`
- Returns only aggregated metrics dict

#### aggregate_class_metrics()
- Computes per-student engagement states
- Sums into class-level percentages
- Returns: `{"on_task": 0.72, "desk_work": 0.15, "off_task": 0.08, "unknown": 0.05}`
- No frame data or per-student identifiers in output

#### database.py
- `aggregated_engagement_metrics` table schema enforces no student names
- `AggregatedEngagementMetric` model includes only metrics, not faces
- Foreign keys link to `Session` (UUID), not to user accounts

### Model Weights & Federated Processing

All computer vision models (YuNet, MediaPipe, gaze ONNX) run **on the deployment machine only**.

- Models are not trained on collected data
- No model updates are sent back to a central server
- Gaze model is trained per-session, locally, and discarded

### Dependency Transparency

Core dependencies:
- **FastAPI** — web framework, no telemetry
- **MediaPipe** — off-device, no telemetry to Google
- **OpenCV** — open-source face detection (YuNet)
- **ONNX Runtime** — open-source inference
- **SQLModel** — SQLAlchemy-based ORM, local database
- **Redis** — in-memory data store (can run locally)

None of these dependencies send behavioral telemetry to external services by default.

---

## Compliance Considerations

### GDPR (General Data Protection Regulation)

- **Data Minimization:** ✓ Collect only gaze, discard frames instantly
- **Purpose Limitation:** ✓ Analytics only, no profiling or decision-making
- **Storage Limitation:** ✓ Aggregates only; session data retained for one term, then deleted
- **Subject Rights (Access, Rectification, Erasure):** ✓ Students and teachers can request all their data; aggregated data is rectified by recomputing; session deletion removes all linkage
- **Data Processing Agreement:** Institutional deployments should include DPA with school districts
- **Privacy by Design:** ✓ Documented in this file and code

### FERPA (Family Educational Rights and Privacy Act, US)

- **Personally Identifiable Information (PII):** Engagement metrics are not linked to student names or IDs
- **Educational Records:** Engagement data is institutional property (school's); ReLi does not create individual student records
- **Disclosure Restrictions:** ✓ Metrics shared only with school administrators and teachers, not third parties
- **Parental Consent:** Schools using ReLi should include disclosure in enrollment materials

### State Privacy Laws (CCPA, VCDPA, etc.)

- **Consumer Data Rights:** Students are "consumers"; they have rights to know, delete, and opt out
- **Sale of Personal Information:** ReLi does not sell data; it is used only by the school
- **Sensitive Personal Information (facial recognition):** ✓ System does not create or store facial templates; processed frames are deleted instantly
- **Age Restrictions (COPPA, 13+):** ReLi is typically deployed in middle/high school (13+); parental consent may be required for younger students depending on state law

### Institutional Policy Guidance

When deploying ReLi in a school:
1. **Add to privacy notice:** "ReLi measures classroom engagement via camera; no identifiable data is recorded."
2. **Obtain parental consent** for students under 18 (if required by state law)
3. **Conduct Data Protection Impact Assessment (DPIA)** for GDPR compliance
4. **Document Data Processing Agreement (DPA)** with vendor/IT department
5. **Train teachers** on responsible use (dashboard access is not a surveillance tool)
6. **Publish opt-out policy:** Students can decline participation without academic penalty

---

## Summary

ReLi's privacy architecture rests on three pillars:

| Pillar | Implementation |
|--------|-----------------|
| **Minimal Data** | Gaze only; no emotions, yawns, or biometric templates |
| **Instant Processing** | Frames deleted from memory immediately; only aggregates persist |
| **Transparent Unknowns** | Occluded/undetectable faces marked "unknown", excluded from engagement scoring |

This design was validated by 123 students and teachers who confirmed:
- 92.9% want instant deletion
- 92.9% want unknowns marked transparently
- 75% of students trust gaze as the engagement signal
- 75% of respondents said calibration builds trust

**Privacy is not a restriction; it is the foundation of trust between students, teachers, and the technology.**

---

## References

- **CLAUDE.md** — Technical architecture and data flow
- **ENGAGEMENT-MODEL-DECISIONS.md** — Historical context on design choices
- **Virtubis_Internship_Term_III_Progress_Report_ReLi.pdf** — Full research methodology and survey results
- **backend/app/pipeline/frame_distributor.py** — Central processing pipeline
- **backend/app/pipeline/video_receiver.py** — Video ingestion and frame handling
- **backend/app/services/engagement_service.py** — Aggregation logic
- **backend/app/db/database.py** — Database schema and initialization

---

**Last Updated:** 2026-09-27  
**Maintained by:** ReLi Development Team  
**Questions or Concerns:** [Contact Your School's Privacy Officer]
