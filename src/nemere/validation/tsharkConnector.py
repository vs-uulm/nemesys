"""
TSHARK Connector Module {process|pipeline} Management.

This module provides classes for managing tshark subprocess communication during network packet dissection and validation.
It handles the lifecycle of running tshark processes to parse raw packet data into JSON format with protocol hierarchy
information, enabling efficient multi-packet analysis without restarting the underlying dissection engine.

Key Responsibilities:
    - Initialize and maintain long-running tshark processes for high-throughput parsing
    - Route raw packet bytes through stdin to receive dissected JSON output via pipes
    - Handle process lifecycle (start, write packets, read results, terminate cleanly)
    - Support both streaming mode (TsharkConnector) and oneshot file parsing (TsharkOneshot)

Important Features:
    - Prevents tshark from flagging repeated packets as retransmissions using tcp.analyze_sequence_numbers:FALSE
    - Manages temporary files and pipes for stable JSON stream reading
    - Validates tshark compatibility with required JSON output support
    - Handles process termination and cleanup to avoid resource leaks
    - Diagnoses environment precondition failures (missing tshark, dumpcap permission denied, etc.) with actionable advice

Usage in Validation Workflow:
    1. Instantiate TsharkConnector with appropriate linktype (e.g., ETHERNET, IEEE802_11)
    2. Write packet bytes via writePacket() for real-time dissection
    3. Collect dissected JSON results via readPacket() calls
    4. For batch processing of PCAP files, use TsharkOneshot.readfile() instead

See Also:
    nemere.validation.tsharkParser - Parse tshark JSON into Frame objects
    nemere.alignment.protocols - Protocol-specific field definitions and validation rules
"""

import subprocess
import io
import struct
import time
import logging
import shutil
import os
from packaging.version import Version
from queue import Queue
from tempfile import NamedTemporaryFile
from typing import Dict, Union, Optional, Sequence, Tuple, List


class TsharkEnvironmentError(EnvironmentError):
    """
    Exception raised when tshark or its underlying dependencies (such as dumpcap)
    fail due to environment preconditions (missing binary, permissions, invalid version, etc.).
    """
    pass


def _binary() -> Optional[str]:
    """
    Locates the tshark executable on the system.
    Searches standard system paths as well as PATH.
    """
    pathlist = ["/usr/bin/tshark", "/usr/local/bin/tshark"]
    which_tshark = shutil.which("tshark")
    if which_tshark and which_tshark not in pathlist:
        pathlist.append(which_tshark)
    for tp in pathlist:
        if os.path.isfile(tp) and os.access(tp, os.X_OK):
            logging.getLogger(__name__).debug(f"Selecting tshark from {tp}")
            return tp
    return None


def _diagnose_tshark_failure(
    cmd: Optional[Sequence[Optional[str]]] = None,
    returncode: Optional[int] = None,
    stderr_output: str = "",
    stdout_output: str = "",
    exc: Optional[Exception] = None
) -> TsharkEnvironmentError:
    """
    Analyzes tshark subprocess failures (e.g. dumpcap permission denied, missing binaries,
    incompatible versions, inaccessible files) and returns a TsharkEnvironmentError with
    detailed explanations and actionable steps for the user to resolve the issue.
    """
    cmd_list = [str(c) for c in cmd] if cmd else ["tshark"]
    cmd_str = " ".join(cmd_list)
    combined_output = f"{stderr_output}\n{stdout_output}".strip()
    bin_path = cmd_list[0] if cmd_list and cmd_list[0] != "None" else (_binary() or "tshark")

    # 1. Missing tshark binary
    is_missing_binary = (
        (cmd and cmd[0] is None)
        or (exc and isinstance(exc, FileNotFoundError) and (bin_path in str(exc) or not os.path.exists(bin_path)))
        or (returncode == 127 and "not found" in combined_output.lower() and "dumpcap" not in combined_output)
    )
    if is_missing_binary:
        msg = (
            "tshark executable not found on the system.\n\n"
            "Precondition Failure:\n"
            "  Wireshark / tshark CLI is required for ground truth packet dissections and protocol validation,\n"
            "  but could not be found at /usr/bin/tshark, /usr/local/bin/tshark, or in PATH.\n\n"
            "Resolution Steps:\n"
            "  1. Install tshark on your system:\n"
            "     - Debian/Ubuntu: sudo apt-get update && sudo apt-get install -y tshark\n"
            "     - Fedora/RHEL:   sudo dnf install -y wireshark-cli\n"
            "     - Arch Linux:    sudo pacman -S wireshark-cli\n"
            "     - macOS:         brew install wireshark\n"
            "  2. If tshark is installed in a non-standard path, ensure its directory is added to PATH.\n"
            "  3. If ground truth dissections from tshark are not required, run with '--no-groundtruth' ('-r')."
        )
        return TsharkEnvironmentError(msg)

    # 2. Dumpcap permission denied (e.g. "tshark: Couldn't run /usr/bin/dumpcap in child process: Permission denied")
    if ("Permission denied" in combined_output or (returncode in (1, 126, 127) and "dumpcap" in combined_output)) and ("dumpcap" in combined_output or "child process" in combined_output):
        msg = (
            "tshark failed because dumpcap lacks required execution/capture permissions.\n\n"
            f"Error details:\n"
            f"  {combined_output}\n\n"
            "Precondition Failure:\n"
            "  tshark spawns dumpcap in a child process to capture or inspect network packets, but the current\n"
            "  user lacks the necessary permissions or Linux capabilities to run dumpcap.\n\n"
            "Resolution Steps (choose one):\n"
            "  1. Add your user to the 'wireshark' group:\n"
            "     $ sudo usermod -aG wireshark $USER\n"
            "     (Note: You must log out and log back in for the new group membership to take effect).\n\n"
            "  2. Reconfigure wireshark-common to allow non-superusers:\n"
            "     $ sudo dpkg-reconfigure wireshark-common\n"
            "     (Select <Yes> when prompted to allow non-superusers to capture packets).\n\n"
            "  3. Grant capture capabilities directly to the dumpcap binary:\n"
            "     $ sudo setcap cap_net_raw,cap_net_admin=eip /usr/bin/dumpcap\n"
            "     $ sudo chmod 755 /usr/bin/dumpcap\n\n"
            "  4. If ground truth dissections from tshark are not required, run with '--no-groundtruth' ('-r')."
        )
        return TsharkEnvironmentError(msg)

    # 3. Direct Permission denied on tshark binary
    if (exc and isinstance(exc, PermissionError)) or ("Permission denied" in combined_output and "dumpcap" not in combined_output):
        msg = (
            "Permission denied when executing tshark.\n\n"
            f"Command: {cmd_str}\n"
            f"Error details:\n"
            f"  {combined_output or str(exc)}\n\n"
            "Resolution Steps:\n"
            f"  1. Verify execution permissions on the tshark binary ({bin_path}):\n"
            f"     $ sudo chmod +x {bin_path}\n"
            "  2. Check file ownership and ACL permissions on the binary.\n"
            "  3. If ground truth dissections from tshark are not required, run with '--no-groundtruth' ('-r')."
        )
        return TsharkEnvironmentError(msg)

    # 4. PCAP file missing or unreadable
    if "No such file or directory" in combined_output or ("The file" in combined_output and "exist" in combined_output):
        msg = (
            "tshark could not open or read the specified PCAP file.\n\n"
            f"Command: {cmd_str}\n"
            f"Error details:\n"
            f"  {combined_output}\n\n"
            "Resolution Steps:\n"
            "  1. Check that the PCAP file path exists and is accessible.\n"
            "  2. Verify read permissions on the file and parent directories."
        )
        return TsharkEnvironmentError(msg)

    # 5. Generic tshark failure
    msg = (
        f"tshark process execution failed (exit code: {returncode}).\n\n"
        f"Command: {cmd_str}\n"
        f"Error details:\n"
        f"  {combined_output or 'No error output captured.'}\n\n"
        "Resolution Steps:\n"
        f"  1. Test running the command manually in your terminal:\n"
        f"     $ {cmd_str}\n"
        "  2. Check if the PCAP trace is corrupted or contains unsupported packet encodings.\n"
        "  3. If ground truth dissections from tshark are not required, run with '--no-groundtruth' ('-r')."
    )
    return TsharkEnvironmentError(msg)


class TsharkBase(object):
    def __init__(self):
        self._linktype = None
        self._tshark = None  # type: Union[subprocess.Popen, None]
        self._tsharkqueue = Queue()
        self._tempfile = None  # type: Union[io.BufferedRandom, None]
        self._tempreader = None  # type: Union[io.BufferedReader, None]
        self._version = None

    @property
    def linktype(self):
        return self._linktype

    @property
    def version(self) -> Version:
        return self._version

    @staticmethod
    def check_tshark_compatibility() -> Tuple[Version, bool]:
        bin_path = _binary()
        if bin_path is None:
            raise _diagnose_tshark_failure([None, "-v"], None, "", "")

        cmd = [bin_path, "-v"]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            versiontext = res.stdout
        except subprocess.CalledProcessError as e:
            stderr_str = e.stderr.decode("utf-8", "replace") if e.stderr else ""
            stdout_str = e.stdout.decode("utf-8", "replace") if e.stdout else ""
            raise _diagnose_tshark_failure(cmd, e.returncode, stderr_str, stdout_str, e)
        except PermissionError as e:
            raise _diagnose_tshark_failure(cmd, 126, str(e), "", e)
        except FileNotFoundError as e:
            raise _diagnose_tshark_failure(cmd, 127, str(e), "", e)

        versionlist = versiontext.split(maxsplit=4)
        if len(versionlist) < 3:
            raise TsharkEnvironmentError(
                f"Failed to parse tshark version output:\n{versiontext.decode('utf-8', 'replace')}"
            )
        versionnumber = versionlist[2].rstrip(b".")
        try:
            version = Version(versionnumber.decode())
        except Exception:
            raise TsharkEnvironmentError(
                f"Failed to parse tshark version string '{versionnumber.decode()}'. Output:\n{versiontext.decode('utf-8', 'replace')}"
            )

        if version < Version('2.1.1'):
            raise TsharkEnvironmentError(
                f"Installed tshark version {versionnumber.decode()} does not support JSON output (-T json -x).\n\n"
                f"Precondition Failure:\n"
                f"  tshark >= 2.1.1 is required for dissection parsing.\n\n"
                f"Resolution Steps:\n"
                f"  1. Upgrade tshark to version 2.2+ or 3.x/4.x:\n"
                f"     $ sudo apt-get update && sudo apt-get install --only-upgrade tshark\n"
                f"  2. If ground truth dissections from tshark are not required, run with '--no-groundtruth' ('-r')."
            )
        if version not in (
                Version('2.2.6'), Version('2.6.3'), Version('2.6.5'), Version('2.6.8'),
                Version('3.2.3'), Version('3.2.5'), Version('3.6.2'), Version('4.2.2'),
                Version('4.6.4'),
        ):
            print("WARNING: Unchecked version {} of tshark in use! Dissections may be misfunctioning or faulty. "
                  "Check compatibility of JSON output!\n".format(versionnumber.decode()))
            return version, False
        return version, True

    def __getstate__(self):
        """
        Handling of runtime specific object attributes for pickling. This basically omits all instances of
            io.BufferedReader, io.BufferedRandom, and subprocess.Popen
            that need to be freshly instanciated after pickle.load() anyway.

        :return: The dict of this object for use in pickle.dump()
        """
        return {
            '_TsharkConnector_linktype': self._linktype,
            '_TsharkConnector_version': self._version,
        }

    def __setstate__(self, state: Dict):
        """
        Handling of runtime specific object attributes for pickling.

        :param state: The dict of this object got from pickle.load()
        :return:
        """
        self._linktype = state.get('_TsharkConnector_linktype', None)
        self._version = state.get('_TsharkConnector_version', None)
        self._tsharkqueue = Queue()
        self._tempfile = None
        self._tempreader = None
        self._tshark = None


class TsharkConnector(TsharkBase):
    """
    Class to manage a tshark process and encapsulate the communication with the process' input and output.

    ## Parsing PCAPs with tshark
    For validating inferences with FMS, we parse PCAPs with tshark yielding JSON with raw data via `-T json -x`.
    We use the same process of tshark without restarting to improve performance.
    tshark however detects repeated parsing of the same packet as a retransmission or other "fatal" errors in TCP and
    the payload of the encapsulated protocol does not get dissected any more.
    To prevent this, we use the following tshark parameter to turn off sequence number related analysis for TCP:
    `-o tcp.analyze_sequence_numbers: FALSE`
    """

    # tshark params:
    # -Q : keep quiet, output only real errors on stderr not some infos
    # -a duration:600 : stop the process after five minutes
    # -l : flush output buffering after each packet
    # -n : Disable network object name resolution (such as hostname, TCP and UDP port names)
    # -i - : capture on stdin
    # -T json : set JSON output format
    # -x : print hex of raw data (and ASCII interpretation)
    # -o tcp.analyze_sequence_numbers:FALSE :
    #       prevent error messages associated with the circumstance that it is no true trace tshark gets to dissect
    #       here. Spares the necessity of restarting the tshark process after every packet.
    __tsharkline = [_binary(), "-Q", "-a", "duration:600", "-l", "-n", "-i", "-", "-T", "json", "-x",
                  "-o", "tcp.analyze_sequence_numbers:FALSE",
                  "-o", "tcp.desegment_tcp_streams:FALSE"]

    def __init__(self, linktype: int):
        super().__init__()
        self._linktype = linktype

    @classmethod
    def _get_cmd_line(cls) -> List[str]:
        bin_path = _binary()
        if bin_path is None:
            raise _diagnose_tshark_failure([None], None, "", "")
        return [bin_path, "-Q", "-a", "duration:600", "-l", "-n", "-i", "-", "-T", "json", "-x",
                "-o", "tcp.analyze_sequence_numbers:FALSE",
                "-o", "tcp.desegment_tcp_streams:FALSE"]

    def write_packet(self, paketdata: bytes):
        """
        Write a byte sequence as input message to the tshark process for dissection.

        :param paketdata: The raw bytes of the packet.
        :return: The tshark process that handles the dissection.
        """
        packet = struct.pack("IIII", int(time.time()), 0, len(paketdata), len(paketdata))

        # run tshark to generate json of dissection
        cmd_proc = self._retrieve_process()

        try:
            cmd_proc.stdin.write(packet)  # stdin type: io.BufferedWriter
            cmd_proc.stdin.write(paketdata)
            cmd_proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            stderr_out = ""
            if self._tshark and self._tshark.stderr:
                try:
                    stderr_out = self._tshark.stderr.read().decode("utf-8", "replace")
                except Exception:
                    pass
            raise _diagnose_tshark_failure(
                self._get_cmd_line(),
                self._tshark.poll() if self._tshark else 1,
                stderr_out,
                "",
                exc
            )

    @staticmethod
    def __readlines(pipe: io.BufferedReader, queue: Queue):
        """
        Read the output of tshark from pipe into queue.
        Since stdout looses some bytes at the beginning of the read of subsequent messages after a pause,
        we needed the workaround via a temp file.

        :param pipe: The reader to get the tshark output from.
        :param queue: The queue to write each line of pipe into.
            Originally, this was intended for multiprocessing. May come in handy in the future.
        :return:
        """
        # Wait for file content
        for x in range(300):
            try:
                peeked = pipe.peek(10)  # type: bytes
                if peeked:
                    break
                time.sleep(.01)
            except ValueError as e:
                raise e
        emptywaitcycles = 200
        while emptywaitcycles > 0:
            line = pipe.readline()
            if line and line != "\n":
                queue.put(line)
            else:
                emptywaitcycles -= 1
                for x in range(10):
                    if pipe.peek(10):
                        line = pipe.readline()
                        queue.put(line)
                        break
                    time.sleep(.01)
                break

    def read_packet(self):
        """
        Read a dissected packet definition from the queue.

        :raises TimeoutError: A TimeoutError if no data is waiting in the queue.
        :raises ValueError: A ValueError if the JSON was incomplete.
        :return: A JSON string, trimmed and superficially validated.
        """
        logger = logging.getLogger(__name__)
        assert self._tempreader is not None and not self._tempreader.closed, "Call writePacket() first"

        import threading
        readThread = threading.Thread(target=TsharkConnector.__readlines, args=(self._tempreader, self._tsharkqueue))
        readThread.start()
        logging.getLogger(__name__).info("Wait for queue to fill from the tshark-pipe...")
        for timeout in range(20):
            if self._tsharkqueue.empty():
                time.sleep(.05)
                logging.getLogger(__name__).debug(f"Wait a little for queue to fill... {timeout:02d}")
            else:
                break
        print("Wait for tshark output (max 20s)...")
        readThread.join(20.0)

        if self._tshark and self._tshark.poll() is not None:
            stderr_out = ""
            if self._tshark.stderr:
                try:
                    stderr_out = self._tshark.stderr.read().decode("utf-8", "replace")
                except Exception:
                    pass
            raise _diagnose_tshark_failure(
                self._get_cmd_line(),
                self._tshark.poll(),
                stderr_out,
                ""
            )

        if readThread.is_alive() or self._tsharkqueue.empty():
            raise TimeoutError("tshark timed out with no result.")

        logging.getLogger(__name__).info("Queue filled. Capture tshark JSON output.")

        tjson = ""
        while not self._tsharkqueue.empty():
            queueEntry = self._tsharkqueue.get_nowait()
            try:
                tjson += queueEntry.decode("utf-8")
            except UnicodeDecodeError as e:
                logger.info(f"Ignored and replaced offending character due to {e}")
                tjson += queueEntry.decode("utf-8", "replace")

        if tjson == ']\n':
            return None
        tjsonS = tjson.strip(", \n")
        tjsonS = tjsonS.strip()
        tjsonBegin = tjsonS[:40].replace(" ","").replace("\n","")
        if tjsonBegin.startswith(',{"_index":'):
            tjsonS = tjsonS[1:]
        if tjsonBegin.startswith('{"_index":'):
            tjsonS = "[\n" + tjsonS
        if not tjsonS.startswith("["):
            # Rather fail than amend by >>> tjsonS = "[\n" + tjsonS
            raise ValueError("Result from tshark was incomplete. It started with: {}".format(tjsonS[:40]))
        if not tjsonS.endswith("]"):
            tjsonS += "]\n"

        return tjsonS

    def _retrieve_process(self) -> subprocess.Popen:
        """
        Retrieve the running tshark process or start a new one if none is open.

        :return: A running tshark process, to await packets written to it via :func:`writePacket()`.
        """
        # if there is a tshark process running...
        if self._tshark is not None and self._tshark.poll() is None \
            and (self._tempfile is None or self._tempreader is None
                 or self._tempfile.closed or self._tempreader.closed):
                # ... there must also be an open self._tempfile and self._tempreader
                self.terminate(2)

        if self._tshark is None or self._tshark.poll() is not None:
            self._version = TsharkConnector.check_tshark_compatibility()[0]

            header = struct.pack("IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 0x7fff, self._linktype)

            # create tempfile
            self._tempfile = NamedTemporaryFile()
            self._tempreader = open(self._tempfile.name, "rb")
            cmd = self._get_cmd_line()
            try:
                self._tshark = subprocess.Popen(
                    cmd,
                    stdout=self._tempfile,
                    stdin=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )
                self._tshark.stdin.write(header)
                self._tshark.stdin.flush()
            except (BrokenPipeError, OSError, PermissionError) as exc:
                stderr_out = ""
                if self._tshark and self._tshark.stderr:
                    try:
                        stderr_out = self._tshark.stderr.read().decode("utf-8", "replace")
                    except Exception:
                        pass
                raise _diagnose_tshark_failure(
                    cmd,
                    self._tshark.poll() if self._tshark else 1,
                    stderr_out,
                    "",
                    exc
                )

            time.sleep(.3)
            if self._tshark.poll() is not None:
                stderr_out = ""
                if self._tshark.stderr:
                    try:
                        stderr_out = self._tshark.stderr.read().decode("utf-8", "replace")
                    except Exception:
                        pass
                raise _diagnose_tshark_failure(
                    cmd,
                    self._tshark.poll(),
                    stderr_out,
                    ""
                )

        assert self._tshark is not None and self._tshark.poll() is None \
               and self._tempfile is not None and self._tempreader is not None \
               and not self._tempfile.closed and not self._tempreader.closed

        return self._tshark

    def terminate(self, wait=2):
        """
        Closes the running tshark process if any.
        Should be called after all messages are parsed and always before the program is closed.

        :param wait: Wait for the process with timeout (see Popen.wait)
        """
        # poll returns None if tshark running
        if self._tshark is not None and self._tshark.poll() is None:
            self._tshark.terminate()
            if wait:
                self._tshark.wait(wait)
                if self._tshark.poll() is None:
                    # still running
                    print("kill", self._tshark.pid)
                    self._tshark.kill()
                    if self._tshark.poll() is None:
                        # still running
                        raise ChildProcessError("tshark process could not be terminated.")

        if self._tempreader:
            self._tempreader.close()
        if self._tempfile:
            self._tempfile.close()

        assert self._tshark is None or self._tshark.poll() is not None

    def is_running(self):
        """
        :return: whether a tshark process is running.
        """
        return self._tshark.poll() is None if self._tshark else False


class TsharkOneshot(TsharkBase):
    __tsharkline = [_binary(), "-Q", "-l", "-n", "-T", "json", "-x",
                  "-o", "tcp.analyze_sequence_numbers:FALSE",
                  "-o", "tcp.desegment_tcp_streams:FALSE", "-r"]

    def __init__(self):
        super().__init__()
        self._version = TsharkBase.check_tshark_compatibility()[0]

    @classmethod
    def _get_cmd_line(cls) -> List[str]:
        bin_path = _binary()
        if bin_path is None:
            raise _diagnose_tshark_failure([None], None, "", "")
        return [bin_path, "-Q", "-l", "-n", "-T", "json", "-x",
                "-o", "tcp.analyze_sequence_numbers:FALSE",
                "-o", "tcp.desegment_tcp_streams:FALSE", "-r"]

    def readfile(self, pcapfilename: str) -> str:
        if not os.path.exists(pcapfilename):
            raise _diagnose_tshark_failure(
                self._get_cmd_line() + [pcapfilename],
                returncode=1,
                stderr_output=f"The file '{pcapfilename}' doesn't exist (No such file or directory)."
            )

        cmd = self._get_cmd_line() + [pcapfilename]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            tstdout = res.stdout
        except subprocess.CalledProcessError as e:
            stderr_str = e.stderr.decode("utf-8", "replace") if e.stderr else ""
            stdout_str = e.stdout.decode("utf-8", "replace") if e.stdout else ""
            raise _diagnose_tshark_failure(cmd, e.returncode, stderr_str, stdout_str, e)
        except PermissionError as e:
            raise _diagnose_tshark_failure(cmd, 126, str(e), "", e)
        except FileNotFoundError as e:
            raise _diagnose_tshark_failure(cmd, 127, str(e), "", e)

        jsontext = tstdout.decode("utf-8", "replace")
        return jsontext
