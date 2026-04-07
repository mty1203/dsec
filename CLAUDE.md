# Nanonis STM MCP Project Plan

## 1. Project goal

Build a **local Python MCP server** that connects to the **Nanonis TCP Programming Interface** and lets an AI client safely interact with an STM through a constrained control layer.

The system should support:

1. Reading current STM status
2. Reading current scan configuration
3. Reading metadata for the latest acquired frame
4. Setting bias and setpoint within hard safety limits
5. Starting and stopping a bounded survey scan
6. Withdrawing the tip
7. Audit logging for every tool invocation
8. Simulator-first testing before any real hardware control

The core architecture should be:

`Nanonis adapter -> Safety broker -> MCP server -> AI client`

The main principle is:

**Do not let the LLM send raw Nanonis TCP commands directly.**

---

## 2. Scope for v1

### In scope

- `get_status`
- `get_scan_config`
- `get_latest_frame_meta`
- `set_bias_safe`
- `set_setpoint_safe`
- `start_survey_scan_safe`
- `stop_scan`
- `withdraw_tip`
- `arm_writes` / `disarm_writes`
- dry-run support for all write tools
- structured logging
- simulator integration
- mock adapter tests

### Out of scope for v1

- auto approach
- tip shaping
- pulse
- coarse motor motion
- feedback-off automation
- autonomous spectroscopy loops
- remote HTTP deployment

The first version should only expose **read operations and low-risk write operations**.

---

## 3. Technology choices

- **Language:** Python 3.11+
- **MCP transport:** `stdio` for v1
- **Instrument interface:** Nanonis TCP Programming Interface
- **Testing path:** Mock adapter -> Simulator -> Real hardware
- **Optional TCP library:** isolate vendor/library-specific code inside `adapter/`

For v1, only local `stdio` transport should be implemented. HTTP can wait until later.

---

## 4. System architecture

The implementation should be split into four layers.

### A. Nanonis adapter

Responsible only for instrument communication.

Responsibilities:

- connect / reconnect
- read current status
- read scan config
- read latest frame metadata
- set bias
- set setpoint
- start survey scan
- stop scan
- withdraw tip

This layer should not contain AI logic or policy logic.

### B. Safety broker

Responsible for all safety and policy enforcement.

Responsibilities:

- parameter range checks
- state-machine checks
- write enable / disable
- approval requirements
- dry-run mode
- fail-closed behavior
- audit logging
- automatic disarm on fault

All write operations must go through this layer.

### C. MCP server

Expose the safe capabilities as MCP tools, resources, and prompts.

### D. AI client

Claude Code, ChatGPT, Codex, or another agent should only interact through MCP tools.

---

## 5. Repository layout

```text
nanonis-stm-mcp/
ââ pyproject.toml
ââ README.md
ââ .env.example
ââ src/
â  ââ nanonis_stm_mcp/
â     ââ __init__.py
â     ââ config.py
â     ââ models.py
â     ââ logging_utils.py
â     ââ state_machine.py
â     ââ limits.py
â     ââ adapter/
â     â  ââ __init__.py
â     â  ââ base.py
â     â  ââ nanonis_tcp_adapter.py
â     â  ââ mock_adapter.py
â     â  ââ simulator_adapter.py
â     ââ safety/
â     â  ââ __init__.py
â     â  ââ broker.py
â     â  ââ approvals.py
â     â  ââ validators.py
â     ââ storage/
â     â  ââ __init__.py
â     â  ââ audit_log.py
â     â  ââ image_index.py
â     ââ workflows/
â     â  ââ __init__.py
â     â  ââ survey.py
â     ââ mcp/
â     â  ââ __init__.py
â     â  ââ server.py
â     â  ââ tools.py
â     â  ââ resources.py
â     â  ââ prompts.py
â     ââ cli.py
ââ tests/
â  ââ test_limits.py
â  ââ test_state_machine.py
â  ââ test_safety_broker.py
â  ââ test_mock_adapter.py
â  ââ test_mcp_tools.py
â  ââ test_simulator_smoke.py
ââ docs/
   ââ architecture.md
   ââ safety.md
   ââ simulator_setup.md
   ââ operator_runbook.md
```

---

## 6. Core interfaces

### 6.1 Adapter interface

Define an abstract adapter interface first.

```python
class BaseNanonisAdapter(Protocol):
    def connect(self) -> None: ...
    def close(self) -> None: ...
    def get_status(self) -> STMStatus: ...
    def get_scan_config(self) -> ScanConfig: ...
    def get_latest_frame_meta(self) -> LatestFrameMeta: ...
    def set_bias(self, bias_v: float) -> None: ...
    def set_setpoint(self, current_a: float) -> None: ...
    def start_survey_scan(self, req: SurveyScanRequest) -> ScanStartResult: ...
    def stop_scan(self) -> None: ...
    def withdraw_tip(self) -> None: ...
```

### 6.2 Recommended implementation order

1. `MockAdapter`
2. `SimulatorAdapter`
3. `NanonisTcpAdapter`

This keeps the MCP and safety layers testable before any real hardware integration.

---

## 7. Data models

Use `pydantic` or `dataclasses` for structured tool I/O.

### `STMStatus`

- `connected`
- `scan_running`
- `feedback_on`
- `bias_v`
- `setpoint_a`
- `current_a`
- `z_m`
- `x_m`
- `y_m`
- `timestamp`

### `ScanConfig`

- `center_x_m`
- `center_y_m`
- `size_x_m`
- `size_y_m`
- `angle_deg`
- `pixels_x`
- `pixels_y`
- `speed_lines_per_s`

### `LatestFrameMeta`

- `file_path`
- `preview_path`
- `acquired_at`
- `channels`
- `width_m`
- `height_m`
- `center_x_m`
- `center_y_m`

### `SurveyScanRequest`

- `center_x_m`
- `center_y_m`
- `size_x_m`
- `size_y_m`
- `pixels_x`
- `pixels_y`
- `speed_lines_per_s`
- `comment`

### `LimitsConfig`

- `max_abs_bias_v`
- `max_setpoint_a`
- `max_scan_size_m`
- `max_speed_lines_per_s`
- `max_pixels`
- `write_enabled`
- `require_manual_approval`
- `allow_withdraw_without_arm`

---

## 8. Safety broker design

The safety broker is the most important part of the system.

### 8.1 Responsibilities

- Validate all parameters
- Enforce state-machine rules
- Require write arming for write tools
- Support dry-run mode
- Audit every action
- Enter fail-safe state on exceptions
- Automatically disarm on fault

### 8.2 State machine

Recommended initial states:

- `DISCONNECTED`
- `CONNECTED_IDLE`
- `SCANNING`
- `PAUSED`
- `FAULT`

Recommended rules:

- `start_survey_scan_safe` only allowed in `CONNECTED_IDLE`
- `set_bias_safe` only allowed in `CONNECTED_IDLE`
- `set_setpoint_safe` only allowed in `CONNECTED_IDLE`
- `stop_scan` only allowed in `SCANNING`
- `withdraw_tip` allowed in any non-`DISCONNECTED` state
- adapter exceptions transition the broker to `FAULT`

### 8.3 Initial hard limits

Suggested conservative defaults:

- `abs(bias_v) <= 0.3`
- `0 < setpoint_a <= 500e-12`
- `scan_size <= 300e-9`
- `speed_lines_per_s <= 20`
- `pixels_x, pixels_y <= 1024`

These values should be configurable through environment variables or a config file.

### 8.4 Dual protection

- all write operations require `arm_writes(duration_s=300)` first
- arm automatically expires
- `withdraw_tip` may remain available even when writes are disarmed
- high-risk operations are not exposed in v1

---

## 9. MCP server design

### 9.1 Transport

Implement **stdio** transport only for v1.

Important rule:

- `stdout` must be reserved for MCP messages only
- logs must go to `stderr`

### 9.2 Tools

#### Read-only tools

- `stm_get_status()`
- `stm_get_scan_config()`
- `stm_get_latest_frame_meta()`
- `stm_get_limits()`
- `stm_get_state_machine_state()`

#### Control tools

- `stm_arm_writes(duration_s: int = 300)`
- `stm_disarm_writes()`
- `stm_set_bias_safe(bias_v: float, dry_run: bool = False)`
- `stm_set_setpoint_safe(setpoint_a: float, dry_run: bool = False)`
- `stm_start_survey_scan_safe(req: SurveyScanRequest, dry_run: bool = False)`
- `stm_stop_scan(dry_run: bool = False)`
- `stm_withdraw_tip(dry_run: bool = False)`

#### Diagnostic tools

- `stm_ping()`
- `stm_reconnect()`
- `stm_get_recent_audit_log(limit: int = 20)`

### 9.3 Resources

- `stm://status/live`
- `stm://limits/config`
- `stm://latest-frame/meta`
- `stm://audit/recent`
- `stm://operator/runbook`

### 9.4 Prompts

- `survey_surface_prompt`
- `suggest_next_scan_prompt`
- `safe_operator_prompt`

Prompts should suggest actions, not directly bypass the safety layer.

---

## 10. Adapter implementation notes

### 10.1 Implementation priority

Codex should keep all vendor-specific code isolated inside `adapter/`.

### 10.2 Recommended sequence

1. Build and test with `MockAdapter`
2. Add `SimulatorAdapter`
3. Add real `NanonisTcpAdapter`

### 10.3 Adapter requirements

- single command queue
- timeout-bounded calls
- exception wrapping
- reconnect support
- minimal shared state

For v1, do not attempt parallel command execution.

---

## 11. Logging and audit

Implement structured JSONL audit logging.

Each tool invocation should record:

- `timestamp`
- `actor`
- `tool_name`
- `args`
- `dry_run`
- `pre_state`
- `post_state`
- `allowed` / `denied`
- `adapter_result`
- `error`

Recommended outputs:

- `logs/audit.jsonl`
- `logs/server.log`

Under `stdio` transport, standard logs must not go to `stdout`.

---

## 12. Testing plan

### 12.1 Unit tests

#### `test_limits.py`

- reject bias above limit
- reject setpoint above limit
- reject scan size above limit

#### `test_state_machine.py`

- survey can only start from idle
- cannot start a second scan while already scanning
- withdraw remains allowed

#### `test_safety_broker.py`

- all writes rejected when not armed
- dry-run does not touch adapter
- adapter exception triggers fault + disarm

#### `test_mock_adapter.py`

- status reads are consistent
- start/stop scan transitions work correctly

#### `test_mcp_tools.py`

- tool schema is valid
- responses are structured
- errors are normalized

### 12.2 Integration tests

Use the simulator for a smoke test workflow:

1. connect
2. get status
3. arm writes
4. dry-run set bias
5. dry-run survey
6. real set bias within limits
7. start small survey
8. stop scan
9. withdraw tip
10. disarm writes

### 12.3 MCP debugging

Use MCP Inspector after the server is implemented.

---

## 13. Development milestones

### Milestone 0 â Bootstrap

Goal: repository is installable, testable, and runnable.

#### Tasks

- create project scaffolding
- add `pyproject.toml`
- add `pytest`, `ruff`, `mypy`
- implement config loader
- implement core models
- add minimal CLI entrypoint

#### Acceptance criteria

- `pytest` runs
- package imports cleanly
- CLI help command works

---

### Milestone 1 â Mock + safety core

Goal: state machine and safety layer work without hardware.

#### Tasks

- implement `BaseNanonisAdapter`
- implement `MockAdapter`
- implement `LimitsConfig`
- implement `StateMachine`
- implement `SafetyBroker`
- implement JSONL audit log

#### Acceptance criteria

- unit tests pass
- writes are rejected when not armed
- dry-run produces expected action plan

---

### Milestone 2 â MCP v1

Goal: MCP server exposes safe tools, resources, and prompts.

#### Tasks

- implement MCP server with Python SDK / FastMCP
- register tools, resources, prompts
- ensure logs go to `stderr`
- add health check tool
- write operator runbook

#### Acceptance criteria

- MCP Inspector sees all tools
- read tools execute correctly
- dry-run write tools execute correctly

---

### Milestone 3 â Simulator adapter

Goal: connect to a simulated Nanonis environment.

#### Tasks

- implement `SimulatorAdapter`
- support status reads
- support scan config reads
- support latest frame metadata reads
- support bias set, stop scan, withdraw

#### Acceptance criteria

- smoke test completes in simulator
- faults are logged and disarm writes

---

### Milestone 4 â Real TCP adapter

Goal: connect to a real Nanonis system.

#### Tasks

- implement `NanonisTcpAdapter`
- isolate optional vendor dependency
- add timeout and reconnect behavior
- wrap all vendor exceptions

#### Acceptance criteria

- real hardware status read works
- real scan config read works
- real latest frame metadata read works
- dry-run write tools work on real setup

---

### Milestone 5 â Safe survey workflow

Goal: make the system useful for supervised AI-assisted scanning.

#### Tasks

- implement `start_survey_scan_safe`
- unify request schema
- add default parameters
- index latest image after acquisition
- implement `suggest_next_scan_prompt`

#### Acceptance criteria

- AI can inspect state and recent frame metadata
- AI can suggest the next survey step
- operator can arm and execute bounded survey scans

---

### Milestone 6 â Human in the loop

Goal: require explicit human approval for risky control flow.

#### Tasks

- implement approval token or session approval gate
- add expiration logic
- add cooldown logic
- auto-disarm on disconnect or crash

#### Acceptance criteria

- no approval means no write action
- expired approvals are rejected
- client interruption revokes armed state

---

## 14. Ordered Codex task list

You can hand these prompts to Codex in order.

### Prompt 1

Create a Python project called `nanonis-stm-mcp` with pyproject, pytest, ruff, mypy, and the directory structure below. Implement config loading, core dataclasses or pydantic models, and a minimal CLI entrypoint.

### Prompt 2

Implement `BaseNanonisAdapter`, `MockAdapter`, `StateMachine`, `LimitsConfig`, and `SafetyBroker`. Add unit tests for limit validation, state transitions, arm/disarm, dry-run behavior, and fault handling.

### Prompt 3

Implement JSONL audit logging and structured stderr logging. Ensure the design is safe for MCP stdio transport by never printing non-protocol content to stdout.

### Prompt 4

Implement an MCP server using the Python MCP SDK / FastMCP exposing the tools, resources, and prompts defined in the docs. Add tests that invoke tool handlers directly.

### Prompt 5

Add a simulator adapter and a smoke-test workflow: connect, get status, arm writes, dry-run set bias, dry-run survey, stop scan, withdraw, disarm.

### Prompt 6

Add a real `NanonisTcpAdapter` using an optional dependency if installed; otherwise raise a clear optional dependency error. Keep all vendor-specific calls isolated inside `adapter/`.

### Prompt 7

Implement `start_survey_scan_safe` with bounded parameters, approval checks, state-machine checks, timeout handling, and post-scan frame indexing.

### Prompt 8

Add operator docs: setup, simulator-first workflow, emergency stop procedure, and safety policy.

---

## 15. Constraints for Codex

Use these implementation constraints.

```text
Constraints:
- Python 3.11+
- Use stdio MCP transport only in v1
- Never write logs to stdout
- All write operations must go through SafetyBroker
- Support dry_run on all write tools
- All adapter calls must be timeout-bounded and exception-wrapped
- No autonomous approach, tip shaping, pulse, or coarse motion in v1
- Keep vendor/library-specific code isolated in adapter/
- Provide a mock adapter so the full MCP layer is testable without hardware
- Provide JSON-schema-friendly tool inputs/outputs
- Include audit logging for every tool invocation
- Fail closed on errors: disarm writes and mark broker FAULT when appropriate
```

---

## 16. Recommended rollout path

### v1

- local stdio MCP server
- safe read tools
- low-risk write tools
- full mock testability
- simulator smoke test

### v2

- latest-frame preview resource
- ROI suggestion
- image quality heuristics
- scan-completion watcher
- optional local authenticated HTTP transport

### v3

- STS point selection
- drift-aware recentering
- scan-to-scan quality heuristics
- AI recommendation loop with human approval

### v4

- semi-automated spectroscopy workflows
- separate approval lane for higher-risk actions
- optional tip-conditioning hooks

---

## 17. Practical guidance

The most important sequencing rules are:

1. **Simulator first, real hardware second**
2. **Mock adapter and safety broker before MCP exposure**
3. **AI should first suggest actions, not directly own unsafe control loops**

This plan is intentionally conservative. The first success criterion is not âfull autonomous STM,â but rather:

**a safe, auditable, simulator-tested MCP layer that can support supervised AI-assisted STM workflows.**
