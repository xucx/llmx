package llmx

import (
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

// callsLog builds a log whose newest reply makes the named tool calls, each with
// its name as ID.
func callsLog(names ...string) *MemorySession {
	reply := &Reply{BaseSeq: 1}
	for _, name := range names {
		reply.ToolCalls = append(reply.ToolCalls, ToolCall{ID: name, Name: name, Arguments: "{}"})
	}
	return NewMemorySession(NewInputEvent(NewUserInput(InputQueue, "go")), NewReplyEvent(reply))
}

func plainTool(t *testing.T, name string, invoke func(ToolContext) (any, error)) *Tool {
	t.Helper()
	tool, err := NewRawTool(name, "", nil, func(ctx ToolContext, _ string) (any, error) { return invoke(ctx) })
	if err != nil {
		t.Fatal(err)
	}
	return tool
}

func resultOf(t *testing.T, s Session, id string) *ToolResult {
	t.Helper()
	events, _, err := s.Load(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for _, event := range events {
		if event.ToolResult != nil && event.ToolResult.CallID == id {
			return event.ToolResult
		}
	}
	return nil
}

// driveBg runs Drive in the background until the test ends; the returned
// channel yields its error.
func driveBg(ctx context.Context, s Session, opts DriveOptions, execs ...Executor) <-chan error {
	done := make(chan error, 1)
	go func() {
		_, err := Drive(ctx, s, &Agent{Model: "m"}, opts, execs...)
		done <- err
	}()
	return done
}

func TestApprovedCallRunsWhileASlowOneOfTheSameReplyGoesOn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := callsLog("slow", "ask")
		release := make(chan struct{})
		var slow, models atomic.Int32
		tools := ToolExecutor(
			plainTool(t, "slow", func(ToolContext) (any, error) { slow.Add(1); <-release; return "slow", nil }),
			plainTool(t, "ask", func(ctx ToolContext) (any, error) {
				if ctx.Answer() == nil {
					return &Ask{}, nil
				}
				return "approved", nil
			}),
		)
		model := ExecutorFunc{
			CanFunc: func(e *Effect) bool { return e.CallModel != nil },
			ExecFunc: func(_ context.Context, _ *State, e *Effect) ([]*Event, error) {
				models.Add(1)
				return []*Event{NewReplyEvent(&Reply{BaseSeq: e.CallModel.BaseSeq, Text: "done"})}, nil
			},
		}
		done := driveBg(t.Context(), s, DriveOptions{ExitWhenIdle: true}, tools, model)
		synctest.Wait()
		if err := s.Append(t.Context(), -1, NewToolAnswerEvent(&ToolAnswer{CallID: "ask"})); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if r := resultOf(t, s, "ask"); r == nil || r.Value != "approved" {
			t.Fatalf("the approved call waits for the slow one: %+v", r)
		}
		if slow.Load() != 1 || models.Load() != 0 {
			t.Fatalf("slow ran %d times, model %d", slow.Load(), models.Load())
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if slow.Load() != 1 || models.Load() != 1 || resultOf(t, s, "slow").Value != "slow" {
			t.Fatalf("slow ran %d times, model %d", slow.Load(), models.Load())
		}
	})
}

// Events appended during a model call move the seq its effect is named after.
func TestOneModelCallAtATime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewMemorySession(NewInputEvent(NewUserInput(InputQueue, "go")))
		release := make(chan struct{})
		var bases []int64
		var mu sync.Mutex
		model := ExecutorFunc{
			CanFunc: func(e *Effect) bool { return e.CallModel != nil },
			ExecFunc: func(_ context.Context, _ *State, e *Effect) ([]*Event, error) {
				mu.Lock()
				bases = append(bases, e.CallModel.BaseSeq)
				mu.Unlock()
				<-release
				return []*Event{NewReplyEvent(&Reply{BaseSeq: e.CallModel.BaseSeq, Text: "ok"})}, nil
			},
		}
		done := driveBg(t.Context(), s, DriveOptions{ExitWhenIdle: true}, model)
		synctest.Wait()
		for _, event := range []*Event{NewPatchEvent(map[string]string{"k": "v"}, false), NewInputEvent(NewUserInput(InputInterject, "also"))} {
			if err := s.Append(t.Context(), -1, event); err != nil {
				t.Fatal(err)
			}
			synctest.Wait()
		}
		if len(bases) != 1 {
			t.Fatalf("model calls in flight: %v", bases)
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if len(bases) != 2 {
			t.Fatalf("the interjection was not answered: %v", bases)
		}
	})
}

func TestInterruptCancelsEverythingInFlightFirst(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := callsLog("a", "b")
		var stopped atomic.Int32
		wait := func(ctx ToolContext) (any, error) {
			<-ctx.Done()
			if !errors.Is(context.Cause(ctx), ErrToolInterrupted) {
				t.Errorf("cause: %v", context.Cause(ctx))
			}
			time.Sleep(time.Second) // cleaning up
			stopped.Add(1)
			return nil, context.Cause(ctx)
		}
		done := driveBg(t.Context(), s, DriveOptions{ExitWhenIdle: true},
			ToolExecutor(plainTool(t, "a", wait), plainTool(t, "b", wait)),
			ExecutorFunc{
				CanFunc: func(e *Effect) bool { return e.Emit != nil || e.CallModel != nil },
				ExecFunc: func(_ context.Context, _ *State, e *Effect) ([]*Event, error) {
					if stopped.Load() != 2 {
						t.Error("went on before the canceled calls returned")
					}
					if e.Emit != nil {
						return e.Emit.Events, nil
					}
					return []*Event{NewReplyEvent(&Reply{BaseSeq: e.CallModel.BaseSeq, Text: "new"})}, nil
				},
			})
		synctest.Wait()
		// Other inputs do not disturb what runs.
		for _, mode := range []InputMode{InputInterject, InputQueue} {
			if err := s.Append(t.Context(), -1, NewInputEvent(NewUserInput(mode, "later"))); err != nil {
				t.Fatal(err)
			}
			synctest.Wait()
		}
		select {
		case err := <-done:
			t.Fatal("canceled by an ordinary input", err)
		default:
		}
		if err := s.Append(t.Context(), -1, NewInputEvent(NewUserInput(InputInterrupt, "stop"))); err != nil {
			t.Fatal(err)
		}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if r := resultOf(t, s, "a"); r == nil || r.Error != ErrToolInterrupted.Error() {
			t.Fatalf("result: %+v", r)
		}
	})
}

// An interrupt that was there before the effects started does not cancel them.
func TestOldInterruptDoesNotCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := NewMemorySession(NewInputEvent(NewUserInput(InputInterrupt, "go")),
			NewReplyEvent(&Reply{BaseSeq: 1, ToolCalls: []ToolCall{{ID: "a", Name: "a"}}}))
		done := driveBg(t.Context(), s, DriveOptions{ExitWhenIdle: true}, ToolExecutor(plainTool(t, "a", func(ctx ToolContext) (any, error) {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Minute):
				return &Output{Value: "ok", Final: true}, nil
			}
		})))
		synctest.Wait()
		if err := s.Append(t.Context(), -1, NewPatchEvent(map[string]string{"k": "v"}, false)); err != nil {
			t.Fatal(err)
		}
		if err := <-done; err != nil || resultOf(t, s, "a").Value != "ok" {
			t.Fatal(err, resultOf(t, s, "a"))
		}
	})
}

func TestDriveReturnsAfterItsEffects(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var returned atomic.Bool
		done := driveBg(ctx, callsLog("a"), DriveOptions{}, ToolExecutor(plainTool(t, "a", func(ctx ToolContext) (any, error) {
			<-ctx.Done()
			time.Sleep(time.Second)
			returned.Store(true)
			return nil, ctx.Err()
		})))
		synctest.Wait()
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) || !returned.Load() {
			t.Fatal(err, returned.Load())
		}
	})
}

// flakySession fails to load while broken is set.
type flakySession struct {
	*MemorySession
	broken atomic.Bool
	loads  atomic.Int32
}

func (s *flakySession) Load(ctx context.Context) ([]*Event, int64, error) {
	s.loads.Add(1)
	if s.broken.Load() {
		return nil, 0, errors.New("load failed")
	}
	return s.MemorySession.Load(ctx)
}

func TestFailedLoadSparesWhatRuns(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := &flakySession{MemorySession: callsLog("a")}
		release := make(chan struct{})
		done := driveBg(t.Context(), s, DriveOptions{ExitWhenIdle: true}, ToolExecutor(plainTool(t, "a", func(ctx ToolContext) (any, error) {
			select {
			case <-release:
				return &Output{Value: "ok", Final: true}, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		})))
		synctest.Wait()
		s.broken.Store(true)
		before := s.loads.Load()
		if err := s.Append(t.Context(), -1, NewPatchEvent(map[string]string{"k": "v"}, false)); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if n := s.loads.Load() - before; n != 1 {
			t.Fatalf("loaded %d times", n)
		}
		s.broken.Store(false)
		close(release)
		if err := <-done; err != nil || resultOf(t, s, "a").Value != "ok" {
			t.Fatal(err)
		}
		// With nothing running a failed load is returned.
		s.broken.Store(true)
		if _, err := Drive(t.Context(), s, &Agent{Model: "m"}, DriveOptions{}); err == nil {
			t.Fatal("the failure was swallowed")
		}
	})
}

// A question answered elsewhere does not wait for the person asked here.
func TestAnswerFromElsewhereRunsTheCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := callsLog("ask")
		human := HumanExecutor(func(ctx context.Context, _ ToolCall, _ *ToolAsk) (map[string]any, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		})
		driveBg(t.Context(), s, DriveOptions{}, human, ToolExecutor(plainTool(t, "ask", func(ctx ToolContext) (any, error) {
			if ctx.Answer() == nil {
				return &Ask{}, nil
			}
			return &Output{Value: "yes", Final: true}, nil
		})))
		synctest.Wait()
		if err := s.Append(t.Context(), -1, NewToolAnswerEvent(&ToolAnswer{CallID: "ask"})); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if r := resultOf(t, s, "ask"); r == nil || r.Value != "yes" {
			t.Fatalf("result: %+v", r)
		}
	})
}

func TestClaimIsRecorded(t *testing.T) {
	log := []*Event{
		{ID: "i", Seq: 1, Input: NewUserInput(InputQueue, "go")},
		{ID: "r", Seq: 2, At: 5, Reply: &Reply{BaseSeq: 1, ToolCalls: []ToolCall{{ID: "a", Name: "a"}, {ID: "b", Name: "b"}}}},
	}
	claim := NewToolRunOnceEvent(&ToolRunOnce{CallID: "a"})
	claim.Seq, claim.At = 3, 9
	unknown := NewToolRunOnceEvent(&ToolRunOnce{CallID: "x"})
	unknown.Seq = 4
	state := Fold(append(log, claim, unknown))
	if state.Pending[0].ClaimedAt != 9 || state.Pending[1].ClaimedAt != 0 || state.Pending[0].Since != 5 {
		t.Fatalf("pending: %+v", state.Pending)
	}
	effects := Plan(state, &Agent{Model: "m"})
	at := slices.IndexFunc(effects, func(e Effect) bool { return e.CallTool != nil && e.CallTool.Call.ID == "a" })
	if effects[at].CallTool.ClaimedAt != 9 {
		t.Fatalf("effect: %+v", effects[at].CallTool)
	}
	claim.At = 0
	if state = Fold(append(log, claim)); state.Pending[0].ClaimedAt == 0 {
		t.Fatal("a claim without a time is still a claim")
	}
}
