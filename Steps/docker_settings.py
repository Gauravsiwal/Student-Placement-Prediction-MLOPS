from zenml.config import DockerSettings

docker_settings = DockerSettings(
    image_name="zenml-mlops",
    build_context_root=".",
    dockerfile=None
)
