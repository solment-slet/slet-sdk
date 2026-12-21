from uuid import UUID


class ManifestNotAvailableError(Exception):
    """Тред получен, но сервер не включил в ответ манифест."""

    def __init__(self, thread_id: UUID):
        self.thread_id = thread_id
        super().__init__(
            f"Thread {thread_id} was returned without a manifest: "
            "the 'read_manifest' permission is required, "
            "or pass manifest= explicitly."
        )