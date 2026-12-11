package types

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

type statusError struct {
	code    int
	message string
}

func (e statusError) Error() string   { return e.message }
func (e statusError) StatusCode() int { return e.code }

func TestIsContextLengthError(t *testing.T) {
	for name, test := range map[string]struct {
		err  error
		want bool
	}{
		"nil":       {nil, false},
		"openai":    {statusError{400, `{"error":{"message":"This model's maximum context length is 128000 tokens. However, your messages resulted in 130001 tokens.","code":"context_length_exceeded"}}`}, true},
		"anthropic": {statusError{400, `prompt is too long: 208310 tokens > 200000 maximum`}, true},
		"gemini":    {statusError{400, `The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).`}, true},
		"dashscope": {statusError{400, `Range of input length should be [1, 30720]`}, true},
		"wrapped":   {fmt.Errorf("primary model %q: %w", "gpt", statusError{400, "context_length_exceeded"}), true},
		"no status": {errors.New("Your input exceeds the context window of this model"), true},
		// A rate limit counts tokens too, and waiting fixes it.
		"rate limit":     {statusError{429, `Rate limit reached: maximum context length tokens per minute`}, false},
		"provider error": {statusError{503, `context window service unavailable`}, false},
		"other request":  {statusError{400, `invalid tool schema`}, false},
	} {
		if got := IsContextLengthError(test.err); got != test.want {
			t.Errorf("%s: IsContextLengthError = %v, want %v", name, got, test.want)
		}
	}
}

type timeoutNetError struct{}

func (timeoutNetError) Error() string   { return "i/o timeout" }
func (timeoutNetError) Timeout() bool   { return true }
func (timeoutNetError) Temporary() bool { return true }

func TestClassifyError(t *testing.T) {
	for name, test := range map[string]struct {
		err  error
		want ErrorCode
	}{
		"nil":              {nil, ""},
		"rate_limit_429":   {statusError{429, `{"error":{"message":"Rate limit reached"}}`}, ErrCodeRateLimited},
		"quota_on_429":     {statusError{429, `{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}`}, ErrCodeQuota},
		"quota_402":        {statusError{402, `insufficient balance`}, ErrCodeQuota},
		"arrearage_400":    {statusError{400, `{"code":"Arrearage","message":"Access denied, please make sure your account is in good standing"}`}, ErrCodeQuota},
		"overloaded_503":   {statusError{503, `service unavailable`}, ErrCodeOverloaded},
		"anthropic_529":    {statusError{529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`}, ErrCodeOverloaded},
		"timeout_deadline": {fmt.Errorf("call model: %w", context.DeadlineExceeded), ErrCodeTimeout},
		"timeout_net":      {timeoutNetError{}, ErrCodeTimeout},
		"timeout_504":      {statusError{504, `gateway timeout`}, ErrCodeTimeout},
		"context_len":      {statusError{400, `maximum context length is 128000 tokens`}, ErrCodeContextLength},
		"context_413":      {statusError{413, `payload too large`}, ErrCodeContextLength},
		"content_filter":   {statusError{400, `{"code":"data_inspection_failed","message":"Input data may contain inappropriate content."}`}, ErrCodeContentFilter},
		"auth_401":         {statusError{401, `invalid api key`}, ErrCodeAuth},
		"invalid_req_400":  {statusError{400, `invalid tool schema`}, ErrCodeInvalidRequest},
		"invalid_msg":      {fmt.Errorf("%w: empty message", ErrInvalidMessage), ErrCodeInvalidRequest},
		"explicit_code":    {WithErrorCode(ErrCodeUnavailable, errors.New("not configured")), ErrCodeUnavailable},
		"provider_500":     {statusError{500, `internal server error`}, ErrCodeProvider},
		"joined_fallback": {
			errors.Join(
				fmt.Errorf("primary model: %w", statusError{500, "internal error"}),
				fmt.Errorf("fallback model: %w", WrapProviderError("", 429, 3*time.Second, errors.New("too many requests"))),
			),
			ErrCodeRateLimited,
		},
		"joined_prefers_specific_over_generic": {
			errors.Join(
				fmt.Errorf("primary model: %w", statusError{429, "rate limit"}),
				fmt.Errorf("fallback model: %w", errors.New("connection reset by peer")),
			),
			ErrCodeRateLimited,
		},
	} {
		if got := ClassifyError(test.err); got != test.want {
			t.Errorf("%s: ClassifyError = %q, want %q", name, got, test.want)
		}
	}
}
