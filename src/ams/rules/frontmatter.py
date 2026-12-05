"""frontmatter 解析（保留此路径作为兼容入口，实现已移到 ``ams.frontmatter``）。"""

from ams.frontmatter import FrontmatterError, parse, render

__all__ = ["FrontmatterError", "parse", "render"]
