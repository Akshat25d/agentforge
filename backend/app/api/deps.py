"""Shared route dependencies: app settings and the current workspace."""

from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


def get_workspace_id(settings: SettingsDep) -> str:
    """Until login exists, everyone shares one workspace. Login will replace this."""
    return settings.default_workspace_id


WorkspaceId = Annotated[str, Depends(get_workspace_id)]
