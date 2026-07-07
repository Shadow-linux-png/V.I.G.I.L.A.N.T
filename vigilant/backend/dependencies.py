from vigilant.services import AlertService, DetectionService, NotificationService

alert_service = AlertService()
notification_service = NotificationService()
detection_service = DetectionService(alert_service, notification_service)
