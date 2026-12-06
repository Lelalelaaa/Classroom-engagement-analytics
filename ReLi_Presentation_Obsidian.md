---
aliases:
- ReLi Slides
last_updated: 2026-12-06
status: draft
tags:
- ReLi
- presentation
- computer-vision
- education
title: ReLi Project Presentation
---

# ReLi --- Classroom Engagement Monitoring

> \[!abstract\] Presentation purpose Present ReLi's problem, objectives,
> current technical solution, implementation progress, ethical
> safeguards, and development plan. Keep implemented functionality
> separate from proposed upgrades.

> \[!warning\] Before presenting Replace every **\[CONFIRM\]** or
> **\[ADD\]** item with verified project information. Do not claim model
> accuracy until the human-annotation evaluation has been completed. The
> S-T Analysis upgrade is planned, not part of the currently shipped
> pipeline.

------------------------------------------------------------------------

# Slide 1 --- The Problem: Understanding Classroom Engagement

## Slide content

### The challenge

-   Teachers cannot continuously observe every student in a classroom.
-   Looking away from the board does not necessarily mean a student is
    disengaged.
-   Reading, writing, and taking notes can be genuine forms of learning
    activity.
-   A useful classroom support tool should provide timely information
    without treating observable attention as proof of learning.

### Why it matters

-   Teachers may benefit from an additional view of classroom-level
    engagement.
-   Engagement information should support teacher judgement, not replace
    it.
-   ReLi focuses on observable visual cues, particularly gaze direction
    and head orientation relative to a student's own calibrated
    reference.

### Early survey evidence

  Finding                                                        Result
  ---------------------------------------------------------- ----------
  Teachers who want real-time monitoring                          57.7%
  Participants who found calibration acceptable                   78.6%
  Participants who said calibration builds trust                    75%
  Student rating of notebook-looking as genuine engagement     3.74 / 5

**Survey sample:** 123 participants (71 students and 52 teachers),
according to the ReLi Privacy Policy & Architecture document.

### Current progress

-   ReLi has a working computer-vision pipeline for face detection,
    tracking, head-pose estimation, gaze estimation, calibration, and
    rule-based engagement classification.
-   Human-annotated evaluation is still needed to establish real-world
    performance.
-   Data collection / annotation status: **\[CONFIRM AND ADD CURRENT
    STATUS\]**
-   Expected completion date: **\[ADD DATE OR STATE "TO BE
    CONFIRMED"\]**

## Suggested visual

Use an actual ReLi classroom/demo screenshot or a simple illustration
showing a teacher unable to observe every student at once. If using an
illustration, label it as illustrative rather than project evidence.

## Speaker notes

A teacher has to divide attention between teaching, answering questions,
managing the classroom, and observing students. It is difficult to
continuously monitor everyone. However, engagement is not as simple as
whether a student is looking directly at the board. A student looking
down may be writing notes or reading. ReLi is designed to provide an
additional, observable signal that can help teachers understand
classroom engagement. It does not measure learning itself, and it should
not replace a teacher's judgement.

## Source line

Source: ReLi Term III Survey (123 participants) and ReLi Privacy Policy
& Architecture (2026-09-27). **\[ADD ORIGINAL SURVEY / REPORT CITATION
IF AVAILABLE\]**

------------------------------------------------------------------------

# Slide 2 --- Project Objectives

## Slide content

### Main objective

Develop a classroom computer-vision system that estimates observable
student engagement and presents useful classroom-level information to
teachers.

### Specific objectives

1.  **Detect and track students** in classroom video while maintaining
    temporary track IDs during a session.
2.  **Estimate visual attention cues** using head pose and gaze
    direction.
3.  **Calibrate individually** so each student's board-looking direction
    becomes their personal reference.
4.  **Classify observable states** into `on_task`, `desk_work`,
    `off_task`, and `unknown`.
5.  **Aggregate engagement information** while accounting for detection
    coverage and excluding unknown observations.
6.  **Evaluate the system** against human annotations before making
    accuracy claims.
7.  **Explore S-T Analysis** as a planned extension to represent
    student-active and teacher-active classroom behavior.

## Speaker notes

The project has two stages. The current system estimates engagement
using gaze and head orientation, with individual calibration and
rule-based classification. The first objective is to validate this
pipeline using human-labelled classroom footage. A later planned
direction is S-T Analysis, which aims to describe classroom activity in
terms of student-active and teacher-active behavior. That extension is
still planned and should not be presented as an implemented feature.

## Source line

Source: ReLi current system architecture and project development plan
(2026). **\[ADD INTERNAL DESIGN DOCUMENT / REPORT CITATION\]**

------------------------------------------------------------------------

# Slide 3 --- Proposed Solution and System Design

## Slide content

### Current implemented pipeline

``` text
Classroom Camera
      |
      v
Video Frames (2 FPS)
      |
      v
YuNet Face Detection
      |
      v
Face Tracking
(Greedy IoU + centroid fallback)
      |
      +-------------------------------+
      |                               |
      v                               v
MediaPipe FaceLandmarker       ONNX Gaze Model
Head Pose: yaw/pitch/roll      Gaze estimation
      |                               |
      +---------------+---------------+
                      |
                      v
          Head Pose + Gaze Blend
                      |
                      v
             EMA Smoothing
                      |
                      v
          Per-Student Calibration
                      |
                      v
       Rule-Based State Classification
      on_task / desk_work / off_task / unknown
                      |
                      v
             Rolling History
                      |
                      v
       Per-Student and Class Metrics
                      |
                      v
                Dashboard
```

### Key design decisions

-   **One face detector:** avoids mismatching face detections and
    measurements.
-   **Individual calibration:** a 5-second board-looking period
    establishes each student's personal reference.
-   **Gaze refresh budget:** gaze inference is scheduled across eligible
    faces to control processing cost.
-   **EMA smoothing and hysteresis:** reduce unstable state changes.
-   **Unknown-state handling:** undetected, occluded, too-small, or
    unmeasurable faces are excluded from engagement calculations.

### Inputs, outputs, and parameters

  -----------------------------------------------------------------------
  Category                            Description
  ----------------------------------- -----------------------------------
  Input                               Classroom camera frames

  Processing rate                     2 frames per second

  Main visual signals                 Head pose and gaze direction

  Calibration                         5-second board-looking reference

  State output                        `on_task`, `desk_work`, `off_task`,
                                      `unknown`

  Aggregated output                   On-task ratio, class-level
                                      engagement, coverage

  Main tunable parameters             Gaze/head-pose blend, EMA alpha,
                                      yaw thresholds, desk-work pitch
                                      threshold, rolling-window length,
                                      face-size gate
  -----------------------------------------------------------------------

### Important assumptions and limitations

-   Head orientation and gaze direction are proxies for observable
    attention, not direct measures of learning or understanding.
-   Small or occluded faces may not provide reliable measurements.
-   `unknown` observations are excluded rather than treated as
    disengaged.
-   Numeric thresholds are starting assumptions until tuned and
    evaluated on real classroom footage.

## Planned extension: S-T Analysis

S-T Analysis is a proposed next stage, not part of the current shipped
pipeline.

-   **S:** student-active behavior, such as answering, discussion,
    presenting, or peer review.
-   **T:** teacher-active / student-passive behavior, such as listening
    or looking toward the board.
-   Proposed direction: a YOLO-based behavior detector, S/T counts,
    activity transitions, and a redesigned dashboard.
-   Planned targets such as mAP50 ≥ 0.90 and ≥10 FPS on GPU are targets,
    not achieved results.

## Speaker notes

The current pipeline starts with classroom frames sampled at two frames
per second. YuNet detects faces, and a tracker maintains temporary
identities during the session. MediaPipe estimates head pose, while an
ONNX gaze model provides gaze estimates when the face is large enough.
The signals are blended and smoothed. Each student is calibrated against
their own board-looking reference, then a rule-based engine assigns an
observable state. The system aggregates these states into engagement and
coverage metrics. The key limitation is that this estimates visible
behavior, not whether a student has learned or understood the material.

## Source line

Source: ReLi system architecture and engagement-model design (2026). S-T
Analysis is based on the project's proposed adaptation of Fujita (1987).
**\[ADD FULL PAPER DETAILS FOR FUJITA AND S-T REFERENCES\]**

------------------------------------------------------------------------

# Slide 4 --- Technologies, Implementation, and Current Findings

## Slide content

### Technologies used

  Technology                 Role in ReLi
  -------------------------- ---------------------------------------------------------
  Python                     Main application and ML pipeline
  OpenCV + YuNet             Face detection and video-frame processing
  Face tracking              Temporary per-session student track IDs
  MediaPipe FaceLandmarker   Head-pose estimation
  ONNX Runtime               Gaze model inference
  NumPy                      Numerical processing and measurements
  FastAPI / WebSocket        Video ingestion and real-time communication
  Redis                      Real-time data coordination / caching, where configured
  Database layer             Stores configured session and aggregate data
  Dashboard                  Displays classroom metrics and visual feedback

> \[!info\] Verify before presenting Confirm the exact technologies and
> current deployment configuration in the repository. Do not list a
> technology as actively used if it is only planned or no longer part of
> the running system.

### Implemented components

-   Face detection and tracking.
-   Head-pose and gaze estimation.
-   Per-student calibration.
-   Rule-based state classification.
-   EMA smoothing, hysteresis, and rolling engagement history.
-   Class-level aggregation and coverage-aware metrics.

### Evaluation status

-   Human annotation is required to create ground truth.
-   Detection recall and classification performance must be evaluated
    separately.
-   Planned evaluation includes binary precision / recall / F1,
    three-class confusion analysis, and breakdowns by classroom row and
    face size.
-   No verified accuracy result is available in the project context
    summarized here.

### Evidence to insert

-   **\[ADD\]** Dashboard screenshot.
-   **\[ADD\]** Face detection / tracking screenshot.
-   **\[ADD\]** Example output showing `on_task`, `desk_work`,
    `off_task`, and `unknown`.
-   **\[ADD\]** Annotation progress or evaluation graph, if available.

## Speaker notes

ReLi combines established computer-vision and software tools. The
current implementation already includes face detection, tracking,
head-pose estimation, gaze estimation, calibration, and rule-based
classification. The next important step is not to claim that the system
is accurate, but to measure how well it performs against human
annotations. We will separately assess whether faces are detected and
whether the engagement state is classified correctly. This distinction
matters because a student who is not detected should not automatically
be counted as disengaged.

## Source line

Source: ReLi codebase and system documentation (2026). **\[ADD
repository / technical report reference and date\]**

------------------------------------------------------------------------

# Slide 5 --- Privacy, Ethics, and Responsible AI

## Slide content

### Privacy by design

According to the ReLi Privacy Policy & Architecture document: - Camera
frames are processed transiently in memory at 2 FPS. - The system does
not use microphones, audio, or speech. - The policy states that raw
frames and intermediate facial data are discarded after processing. -
Persistent facial templates and student-name linkage are not intended to
be stored. - Session tracking IDs and calibration references are
temporary.

### Transparency and student rights

-   Students should be informed about what the system measures.
-   Participation should be voluntary where required by the
    institution's policy.
-   Students should be able to opt out or stop participation without
    academic penalty.
-   Teachers should understand that the system estimates observable
    behavior, not learning.

### Fairness and responsible classification

-   `unknown` is excluded from the engagement numerator and denominator.
-   Occluded or undetectable faces should not automatically be scored as
    disengaged.
-   Notebook work and reading can be classified as `desk_work`, rather
    than automatically treated as off-task.
-   The system should support, not replace, teacher judgement.

### Survey evidence

  Survey finding                                          Result
  ----------------------------------------------------- --------
  Want instant in-memory deletion of video frames          92.9%
  Prefer occluded / undetectable faces marked unknown      92.9%
  Find calibration acceptable                              78.6%
  Say calibration builds trust                               75%

**Survey sample:** 123 participants (71 students and 52 teachers).

### Important limitations

-   A written privacy policy does not by itself prove that every
    safeguard is implemented in code.
-   Deployment requires institution-specific consent, data-protection
    review, retention rules, and access controls.
-   The privacy policy and live implementation must be checked for
    consistency, especially around per-student dashboard information,
    temporary tracking IDs, and any debug-video option.
-   If S-T behavior recognition is introduced, the privacy notice and
    risk assessment must be updated to cover the expanded behavior
    analysis.

## Speaker notes

Privacy is a core part of ReLi because classroom video involves
students. The policy describes an approach where frames are processed in
memory and discarded, with no audio collection. The system also uses an
unknown state so that a student who cannot be measured is not
automatically labelled disengaged. It is important to be transparent:
ReLi estimates visible behavior and does not know whether a student is
learning. The project must also verify that the implemented software
matches the written privacy policy and that the school has appropriate
consent and data-protection procedures.

## Source line

Source: ReLi Privacy Policy & Architecture (last updated 2026-09-27);
ReLi Term III Survey (123 participants). **\[ADD applicable
institutional / legal review source if making compliance claims\]**

------------------------------------------------------------------------

# Slide 6 --- Development Methodology and Roadmap

## Slide content

### Development approach

1.  **Define the problem and requirements** --- identify useful
    engagement signals and classroom constraints.
2.  **Build the current pipeline** --- face detection, tracking, head
    pose, gaze, calibration, and classification.
3.  **Design privacy safeguards** --- minimize data, process frames
    transiently, and exclude unknown observations.
4.  **Collect and annotate classroom data** --- create human-labelled
    ground truth with consistent definitions.
5.  **Evaluate and tune** --- measure detection and classification
    performance; tune thresholds using held-out data.
6.  **Integrate and test** --- assess real-time operation, coverage,
    stability, and dashboard usefulness.
7.  **Explore S-T Analysis** --- develop and evaluate the proposed
    behavior-based extension separately.

### Proposed S-T Analysis roadmap

  Week   Planned activity
  ------ -------------------------------------------------------
  1      Camera setup and recording
  2      Annotate approximately 3,000 frames
  3      Train YOLOv8n + proposed IMPDIoU approach
  4      Evaluate and refine false positives / false negatives
  5      Integrate detection pipeline and S/T metrics
  6      System testing
  7      Real classroom testing
  8      Dashboard redesign and polish

> \[!warning\] Roadmap status This is a proposed development plan.
> Update each week with actual completion status before presenting it as
> project progress.

### Why this methodology?

-   Separates implementation from validation.
-   Uses human annotations to assess performance.
-   Reuses the same engagement engine and configuration in live and
    offline evaluation.
-   Makes thresholds measurable and tunable.
-   Treats privacy, fairness, and coverage as system requirements rather
    than final-stage additions.

### Current next steps

-   **\[ADD\]** Confirm classroom video collection status.
-   **\[ADD\]** Complete annotation and inter-annotator agreement
    checks.
-   **\[ADD\]** Run the offline evaluation and report measured results.
-   **\[ADD\]** Decide whether / when to proceed with S-T Analysis.

## Speaker notes

The development process begins with the current gaze and head-pose
pipeline, then moves into systematic validation using human annotations.
We need to measure both detection recall and classification performance
because they represent different failure points. Once the current system
is evaluated, we can tune its parameters and test it in real classroom
conditions. S-T Analysis is a proposed extension and has its own
eight-week roadmap. Keeping these stages separate makes it clear what
has already been built and what remains future work.

## Source line

Source: ReLi development plan and evaluation design (2026). S-T Analysis
roadmap: ReLi project proposal. **\[ADD full research and implementation
references\]**

------------------------------------------------------------------------

# Cross-slide consistency checklist

-   [ ] Say **"estimates observable engagement cues"**, not "measures
    learning."
-   [ ] Keep current gaze/head-pose pipeline separate from planned S-T
    Analysis.
-   [ ] Do not present survey responses as model-accuracy evidence.
-   [ ] Do not report accuracy, F1, mAP, or FPS unless measured and
    documented.
-   [ ] Explain that `unknown` observations are excluded from scoring.
-   [ ] Verify all privacy-policy claims against the actual code and
    deployment configuration.
-   [ ] Add real screenshots instead of generic visuals wherever
    possible.
-   [ ] Add a source line to every slide that uses research, survey
    data, images, or technical claims.
-   [ ] Add actual data-collection status and a realistic completion
    date.
-   [ ] Use "planned," "proposed," or "target" for features and metrics
    not yet implemented or measured.

# Questions to resolve before finalizing the deck

1.  Does the current system run end-to-end from a live classroom camera
    to the dashboard?
2.  How many classroom videos / recording sessions have been collected?
3.  Has human annotation started, and how many frames have been
    labelled?
4.  Is the S-T Analysis upgrade officially approved, or is it still a
    proposal?
5.  What is the expected completion date for data collection and
    evaluation?
6.  Which screenshots or demo clips can be shown publicly, with
    appropriate consent and privacy protection?
7.  Does the teacher dashboard show per-student information, class-level
    summaries, or both?
8.  Is debug video storage disabled in the presentation/demo
    environment?

------------------------------------------------------------------------

# Suggested slide design

-   Use a clean academic layout with a consistent dark navy / white /
    muted blue palette.
-   Keep each slide to one central message and a small number of
    supporting points.
-   Use the system pipeline on Slide 3 as the main visual.
-   Use actual dashboard and model screenshots on Slide 4.
-   Use simple icons for privacy, consent, fairness, and data
    minimization on Slide 5.
-   Keep source lines small but readable at the bottom of each slide.
-   Avoid decorative stock photos if actual project evidence is
    available.
