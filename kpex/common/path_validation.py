#! /usr/bin/env python3
#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2024-2025 Martin Jan Köhler and Harald Pretl
# Johannes Kepler University, Institute for Integrated Circuits.
#
# This file is part of KPEX
# (see https://github.com/iic-jku/kpex).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later
# --------------------------------------------------------------------------------
#

from dataclasses import dataclass, field
import errno
import os
from pathlib import Path
import tempfile
from typing import *
import unicodedata


@dataclass
class FileValidationResult:
    @dataclass
    class Failure:
        path: Path
        reason: str

    working_files: List[Path] = field(default_factory=list)
    failures: List[Failure] = field(default_factory=list)


def _comparison_key(name: str) -> str:
    """
    :return: the name as far as file systems tell names apart at most: in one case, also as Windows compares
             it (ı as I), in one Unicode normalization, also of compatibility equivalence (ZFS with formKC),
             and without the trailing dots and spaces that Windows drops
    """
    folded = unicodedata.normalize('NFKD', name).upper().casefold()
    return unicodedata.normalize('NFKD', folded).rstrip('. ')


def _names_one_file(directory: Path, first: str, second: str) -> bool:
    """
    :param directory: an existing, resolved one, where files by these names are to be created
    :return: whether its file system takes the names for one file, e.g. in another case on macOS and Windows,
             or in another Unicode normalization on macOS, unlike Linux. Only for names that a file system may
             take for one (see _comparison_key), it is asked by creating a file by the first name, in a new
             directory beside them, which keeps the names as they are, also their length, and looking it up by
             the second. Assumed if that fails, e.g. for a name that is too long, as then the run can't write
             it either
    """
    if first == second:
        return True
    if _comparison_key(first) != _comparison_key(second):
        return False
    try:
        with tempfile.TemporaryDirectory(prefix='.kpex-probe-', dir=directory,
                                         ignore_cleanup_errors=True) as probe_directory:
            probe = Path(probe_directory) / first
            probe.touch(exist_ok=False)
            try:
                return (Path(probe_directory) / second).samefile(probe)
            except FileNotFoundError:
                return False
    except OSError:
        return True


def resolved_path(path: Path) -> Path:
    """
    :return: the path as Path.resolve, also for a symbolic link in a loop, for which Path.resolve raises a
             RuntimeError up to Python 3.12, unlike os.path.realpath: the loop is no directory, and nothing can be
             written through it (#982)
    """
    return Path(os.path.realpath(path))


def _nearest_existing(path: Path) -> Optional[Tuple[Path, Tuple[str, ...]]]:
    """
    :param path: a resolved one
    :return: its nearest existing ancestor, or itself, and the names below that; None if not even its root
             exists, e.g. a drive that is not available, which is its own parent
    """
    names: List[str] = []
    # NOTE: os.path.exists, which also takes a name that can't be looked up, e.g. as too long, for none, as
    #       Path.exists only does since Python 3.14
    while not os.path.exists(path):
        if path.parent == path:
            return None
        names.insert(0, path.name)
        path = path.parent
    return path, tuple(names)


def same_file(first: Path, second: Path) -> bool:
    """
    :return: whether the paths name one file: an existing one by any name, e.g. as a hard link, and one to be
             created by the names that its file system doesn't tell apart, e.g. in another case or Unicode
             normalization on macOS (#804)
    """
    # NOTE: resolved, as a directory that doesn't exist yet, created by the writer, is no symbolic link
    first, second = resolved_path(first), resolved_path(second)
    if first == second:
        return True
    if os.path.exists(first) and os.path.exists(second):  # NOTE: see _nearest_existing
        return first.samefile(second)
    first_nearest, second_nearest = _nearest_existing(first), _nearest_existing(second)
    if first_nearest is None or second_nearest is None:
        return False  # NOTE: on a root that is not available, where nothing can be written (see output_alias_problems)
    (first_directory, first_names), (second_directory, second_names) = first_nearest, second_nearest
    if len(first_names) != len(second_names) or not first_directory.samefile(second_directory):
        return False
    # NOTE: the directories below the existing one are created on its file system
    return all(_names_one_file(first_directory, first_name, second_name)
               for first_name, second_name in zip(first_names, second_names))


def lies_in(path: Path, directory: Path) -> bool:
    """
    :return: whether removing the directory removes the path or the file that it links to: whether either is the
             directory or lies below it, by any of their names (see same_file)
    """
    # NOTE: resolved first, as a lexical parent of 'run/../other' is 'run' (see write_destination for '..'),
    #       the entry itself only in its directory, as removing the directory removes a link, not its target
    path = path.absolute()
    entry = resolved_path(path) if path.name in ('', '..') else resolved_path(path.parent) / path.name
    return any(same_file(candidate, directory)
               for file in (entry, resolved_path(path)) for candidate in (file, *file.parents))


def write_destination(path: str | Path) -> Path:
    """
    :return: the file that writing the path replaces: in its directory as the OS finds it, following a symbolic
             link before '..', unlike os.path.abspath, and by its own name, as a replacement replaces a symbolic
             link rather than its target (#804). Only once the OS has found or created that directory by the path
             as given (see create_file_directory): os.path.realpath takes '..' after a component that the OS can't
             traverse, e.g. a file or a symbolic link to nothing, for a step back (#814)
    """
    path = Path(path).absolute()
    return Path(os.path.realpath(path.parent)) / path.name


def create_directory(path: str) -> Path:
    """
    Creates a directory that a run writes into, if it doesn't exist yet, by the path as given, as the OS takes it

    :return: the directory, resolved only once the OS created or found it: os.path.realpath takes '..' after
             a component that is no directory, e.g. a file or a symbolic link to nothing, for a step back, where
             the OS finds none, and os.path.abspath even after a symbolic link, which the OS follows first (#811)
    :raise OSError: if the OS can't create it, e.g. for an empty path
    """
    os.makedirs(path, exist_ok=True)
    return Path(os.path.realpath(path, strict=True))


def _split_name(path: str) -> Tuple[str, str]:
    """
    :return: the directory and the last name of the path, also of one with a separator at its end, as os.makedirs
    """
    head, tail = os.path.split(path)
    return os.path.split(head) if not tail else (head, tail)


def created_directories(path: str) -> List[Path]:
    """
    :return: the directories that create_directory creates for the path, in the order of os.makedirs and where
             the OS creates them: each missing one on the way, also one that the path leaves again with '..', which POSIX creates,
             while Windows drops the name before '..' (#811). Where os.makedirs fails, possibly more
    """
    # NOTE: as os.makedirs, which tests whether each directory on the way exists before it creates any
    names = [path]
    head, tail = _split_name(path)
    while head and tail and not os.path.exists(head):
        names.append(head)
        head, tail = _split_name(head)
    created: List[Path] = []
    for name in reversed(names):
        if _split_name(name)[1] in ('', os.curdir, os.pardir):
            continue  # NOTE: the directory of a name before, which exists by then, or none
        # NOTE: as os.path.realpath, POSIX follows a symbolic link before '..', Windows drops the name first, and
        #       a directory created on the way is none
        directory = Path(os.path.realpath(name))
        if not os.path.lexists(directory) and directory not in created:
            created.append(directory)
    return created


def check_file_spelling(path: str):
    """
    Checks the spelling before any missing directory can be created, even by another output of the run.

    :raise OSError: if the path names a directory, e.g. with a separator or '.' at its end, which Path drops, if a
                    '..' follows a name that the OS finds no directory for, e.g. a file, a symbolic link to nothing
                    or a missing directory
    """
    directory, name = os.path.split(path)
    if name in ('', os.curdir, os.pardir):
        raise IsADirectoryError(errno.EISDIR, 'names a directory', path)
    parts = Path(directory).parts
    for index, part in enumerate(parts):
        prefix = os.path.join(*parts[:index + 1])
        if part == os.pardir and not os.path.isdir(prefix):
            raise NotADirectoryError(errno.ENOTDIR, f"'{os.pardir}' follows no directory", prefix)


def create_file_directory(path: str) -> Path:
    """
    Creates only the directories missing at the end of the path, none that it leaves again with '..' (#814).

    :return: the file, in its directory as the OS found or created it (see write_destination)
    :raise OSError: for an invalid spelling or if the OS can't create the directory
    """
    check_file_spelling(path)
    directory, name = os.path.split(path)
    directory = directory or os.curdir
    # NOTE: not for one that exists, as os.makedirs would create a missing name before a '..' at its end, which
    #       Windows drops with it
    if not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    return Path(os.path.realpath(directory, strict=True)) / name


def _unavailable_root(path: Path) -> Optional[Path]:
    """
    :return: the root of the path if it doesn't exist, e.g. a drive that is not available, else None
    """
    resolved = resolved_path(path)
    return Path(resolved.anchor) if _nearest_existing(resolved) is None else None


def output_alias_problems(outputs: Sequence[Tuple[str, Path]], protected: Sequence[Tuple[str, Path]]) -> List[str]:
    """
    :param outputs: the files that a run writes, each by a description that names it, and its path
    :param protected: the files that it must not overwrite, each by a description that names it, and its path
    :return: a problem for each output that is one of these, or an output before it, by any name (see same_file),
             or that lies on a root that is not available, where it can be neither compared nor written
    """
    problems = []
    for index, (description, path) in enumerate(outputs):
        root = _unavailable_root(path)
        if root is not None:
            problems.append(f'{description} lies on {root}, which is not available')
            continue
        problems.extend(f'{description} would overwrite {other_description}'
                        for other_description, other in (*protected, *outputs[:index]) if same_file(path, other))
    return problems


def validate_files(file_paths: List[str | Path],
                   read_bytes: int = 4) -> FileValidationResult:
    """
    :param file_paths: paths to validate
    :param read_bytes: how much bytes to read from the file
    :return: file validation result object, with the paths as Path, also those given as str

    # Example usage
    files = ["file1.txt", "file2.txt", "missing_file.txt"]
    result = validate_files(files)

    print("Working files:", result.working_files)
    print("Failed files:", result.failures)
    """
    result = FileValidationResult()

    for path in map(Path, file_paths):
        if not path.exists():
            result.failures.append(FileValidationResult.Failure(path, "File does not exist"))
            continue
        if not path.is_file():
            result.failures.append(FileValidationResult.Failure(path, "Not a regular file"))
            continue
        try:
            with open(path, "rb") as f:
                f.read(read_bytes)
            result.working_files.append(path)
        except Exception as e:
            result.failures.append(FileValidationResult.Failure(path, f"Unreadable: {e}"))

    return result


