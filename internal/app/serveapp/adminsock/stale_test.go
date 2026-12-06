package adminsock

import (
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

// shortSockDir is a private directory with a path short enough for a Unix socket (108 bytes on Linux).
func shortSockDir(t *testing.T) string {
	t.Helper()
	tmpRoot := ""
	if runtime.GOOS == "darwin" {
		tmpRoot = "/tmp"
	}
	base, err := os.MkdirTemp(tmpRoot, "gi-as-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(base) })
	if err := os.Chmod(base, 0o700); err != nil {
		t.Fatal(err)
	}
	return base
}

// TestStart_refusesAFileThatIsNotASocket: -admin-socket pointed at an existing regular file refuses to start and
// leaves the file as it was, rather than deleting it to make room.
func TestStart_refusesAFileThatIsNotASocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "notes.txt")
	if err := os.WriteFile(path, []byte("keep me"), 0o600); err != nil {
		t.Fatal(err)
	}
	closeFn, err := Start(http.NewServeMux(), path)
	if err == nil {
		closeFn()
		t.Fatal("Start replaced a regular file at the socket path")
	}
	if !strings.Contains(err.Error(), "not a socket") {
		t.Errorf("err = %v; want it to say the path is not a socket", err)
	}
	if b, rerr := os.ReadFile(path); rerr != nil || string(b) != "keep me" {
		t.Fatalf("the file at the path after the refusal: %q, %v", b, rerr)
	}
}

// TestStart_refusesALiveSocket: a second server given the path of one still answering refuses to start, and the first
// keeps its socket.
func TestStart_refusesALiveSocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "a.sock")
	closeFirst, err := Start(http.NewServeMux(), path)
	if err != nil {
		t.Fatal(err)
	}
	defer closeFirst()
	closeSecond, err := Start(http.NewServeMux(), path)
	if err == nil {
		closeSecond()
		t.Fatal("a second Start took over a socket another server answers on")
	}
	if !strings.Contains(err.Error(), "answering") {
		t.Errorf("err = %v; want it to say another server is answering", err)
	}
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatalf("the first server's socket no longer answers after the refused Start: %v", err)
	}
	_ = c.Close()
}

// TestStart_replacesAStaleSocket: a socket file left by a server that died (nothing answers on it) is replaced.
func TestStart_replacesAStaleSocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "a.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	ln.(*net.UnixListener).SetUnlinkOnClose(false)
	_ = ln.Close() // the file stays, as after a crash
	if _, err := os.Lstat(path); err != nil {
		t.Fatalf("no stale socket file to test with: %v", err)
	}
	closeFn, err := Start(http.NewServeMux(), path)
	if err != nil {
		t.Fatalf("Start over a stale socket: %v", err)
	}
	defer closeFn()
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatalf("the new socket does not answer: %v", err)
	}
	_ = c.Close()
}

// TestClearStale_removesOnlyARefusedSocket: a socket file is removed as stale only when its dial is refused. Any other
// dial error (a timeout, a full backlog, a permission error) can come from a live server, so startup is refused and
// the file is kept.
func TestClearStale_removesOnlyARefusedSocket(t *testing.T) {
	refused := syscall.ECONNREFUSED
	if runtime.GOOS == "windows" {
		refused = wsaeConnRefused
	}
	cases := []struct {
		name    string
		dialErr error
		removed bool
	}{
		{"refused", &net.OpError{Op: "dial", Net: "unix", Err: os.NewSyscallError("connect", refused)}, true},
		{"timeout", &net.OpError{Op: "dial", Net: "unix", Err: os.ErrDeadlineExceeded}, false},
		{"backlog full", &net.OpError{Op: "dial", Net: "unix", Err: os.NewSyscallError("connect", syscall.EAGAIN)}, false},
		{"permission", &net.OpError{Op: "dial", Net: "unix", Err: os.NewSyscallError("connect", syscall.EACCES)}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			path := filepath.Join(shortSockDir(t), "a.sock")
			ln, err := net.Listen("unix", path)
			if err != nil {
				t.Fatal(err)
			}
			ln.(*net.UnixListener).SetUnlinkOnClose(false)
			_ = ln.Close()
			err = clearStale(path, func(string) error { return c.dialErr })
			_, statErr := os.Lstat(path)
			if c.removed {
				if err != nil || !os.IsNotExist(statErr) {
					t.Fatalf("a refused dial: err %v, file still there: %v", err, statErr == nil)
				}
				return
			}
			if err == nil || statErr != nil {
				t.Fatalf("dial error %v: err %v, file kept: %v; want a refusal and the file kept", c.dialErr, err, statErr == nil)
			}
		})
	}
}

// TestStart_closeLeavesASuccessorsSocket: once another server has taken the path, closing the first one leaves the
// successor's socket in place on every platform.
func TestStart_closeLeavesASuccessorsSocket(t *testing.T) {
	path := filepath.Join(shortSockDir(t), "a.sock")
	closeFirst, err := Start(http.NewServeMux(), path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	next, err := net.Listen("unix", path)
	if err != nil {
		t.Fatal(err)
	}
	defer next.Close()
	closeFirst()
	if _, err := os.Lstat(path); err != nil {
		t.Fatalf("closing the first server removed its successor's socket: %v", err)
	}
	c, err := net.Dial("unix", path)
	if err != nil {
		t.Fatalf("the successor's socket does not answer: %v", err)
	}
	_ = c.Close()
}
