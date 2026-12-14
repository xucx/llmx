package llmx

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"sync/atomic"
)

type toolRunKey struct{}

// A toolRun lasts through the append of the tool's outcome. Only tools that
// call RunOnce register a live claimant.
type toolRun struct {
	session Session
	callID  string
	tried   atomic.Bool
	done    chan struct{}
	wait    <-chan struct{}
}

// Session.Append is the durable arbiter. This short-lived index only keeps a
// competing local driver from publishing an "unknown" result ahead of the
// claimant. reflect.Value gives pointer identity without requiring Session
// implementations to be comparable.
type liveCall struct {
	session reflect.Value
	callID  string
}

var liveToolCalls sync.Map // liveCall -> chan struct{}

func (r *toolRun) claim(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !r.tried.CompareAndSwap(false, true) {
		return fmt.Errorf("tool RunOnce already called for %q: %w", r.callID, ErrConflict)
	}
	key := liveCall{reflect.ValueOf(r.session), r.callID}
	done := make(chan struct{})
	if owner, loaded := liveToolCalls.LoadOrStore(key, done); loaded {
		r.wait = owner.(chan struct{})
		return fmt.Errorf("tool call %q already running: %w", r.callID, ErrConflict)
	}
	r.done = done
	event := NewToolRunOnceEvent(&ToolRunOnce{CallID: r.callID})
	err := r.session.Append(ctx, -1, event)
	if errors.Is(err, ErrConflict) {
		return fmt.Errorf("tool call %q already claimed, previous result unknown, do not retry: %w", r.callID, ErrConflict)
	}
	return err
}

func (r *toolRun) finish() {
	if r.done != nil {
		liveToolCalls.Delete(liveCall{reflect.ValueOf(r.session), r.callID})
		close(r.done)
	}
}
