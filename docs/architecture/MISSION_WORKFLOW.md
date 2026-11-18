# Mission Workflow

Status: DRAFT. Pending CAD and protocol freeze.

## 1. Execution Loop

`PERCEPTION -> LOCALIZATION -> PLANNING -> CONTROL -> ACTION -> VERIFICATION`

## 2. Core Mission States

- `IDLE`: Awaiting task assignment
- `NAVIGATE_TO_ZONE`: Transit to target storage or pickup zone
- `DETECT_AND_VERIFY`: Locate target box and validate QR payload
- `ALIGN_AND_PICK`: Precision approach and actuator engagement
- `TRANSPORT`: Transit to dropoff location
- `PLACE_AND_VERIFY`: Release payload and confirm completion
- `RECOVERY` / `SAFE_STOP`: Fault handling and operator alert

## 3. Verification and Recovery

- Every action state requires explicit post-condition verification before advancing.
- Timeout, localization loss, or perception mismatch triggers bounded retry or safe stop.
