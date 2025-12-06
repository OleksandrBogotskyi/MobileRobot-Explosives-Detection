from .types import SafetyState

class SafetyFSM:
    """
    WARNING: повільний режим; ALERT: стоп + лач (до ACK).
    """
    def __init__(self):
        self.state = SafetyState.NORMAL
        self.alert_latched = False

    def step(self, any_warning: bool, any_alert: bool) -> bool:
        prev = self.state
        if any_alert:
            self.state = SafetyState.ALERT
            self.alert_latched = True
        elif any_warning and not self.alert_latched:
            self.state = SafetyState.WARNING
        elif not any_warning and not self.alert_latched:
            self.state = SafetyState.NORMAL
        return prev != self.state

    def ack(self):
        self.alert_latched = False
        self.state = SafetyState.NORMAL
