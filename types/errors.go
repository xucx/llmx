package types

import (
	"context"
	"errors"
	"net"
	"net/http"
	"strings"
	"time"
)

var (
	ErrInvalidMessage = errors.New("invalid message")
	ErrUnsupported    = errors.New("unsupported provider capability")
)

// ErrorCode names a provider-independent failure kind, suitable for structured
// event logs and user-facing error mapping without exposing upstream details.
type ErrorCode string

const (
	ErrCodeRateLimited    ErrorCode = "rate_limited"
	ErrCodeOverloaded     ErrorCode = "overloaded"
	ErrCodeTimeout        ErrorCode = "timeout"
	ErrCodeContextLength  ErrorCode = "context_length_exceeded"
	ErrCodeContentFilter  ErrorCode = "content_filtered"
	ErrCodeAuth           ErrorCode = "authentication_failed"
	ErrCodeQuota          ErrorCode = "quota_exceeded"
	ErrCodeInvalidRequest ErrorCode = "invalid_request"
	ErrCodeUnavailable    ErrorCode = "unavailable"
	ErrCodeProvider       ErrorCode = "provider_error"
)

type StatusCodeError interface {
	error
	StatusCode() int
}

type RetryAfterError interface {
	error
	RetryAfterDuration() time.Duration
}

type CodedError interface {
	error
	ErrorCode() ErrorCode
}

type providerError struct {
	code       ErrorCode
	statusCode int
	retryAfter time.Duration
	err        error
}

func (e *providerError) Error() string { return e.err.Error() }
func (e *providerError) Unwrap() error { return e.err }
func (e *providerError) StatusCode() int {
	return e.statusCode
}
func (e *providerError) RetryAfterDuration() time.Duration {
	return e.retryAfter
}
func (e *providerError) ErrorCode() ErrorCode {
	return e.code
}

// WrapProviderError attaches normalized HTTP status, optional Retry-After, and
// optional explicit ErrorCode metadata to an upstream provider error while
// preserving its original error chain.
func WrapProviderError(code ErrorCode, statusCode int, retryAfter time.Duration, err error) error {
	if err == nil {
		return nil
	}
	return &providerError{
		code:       code,
		statusCode: statusCode,
		retryAfter: retryAfter,
		err:        err,
	}
}

// WithErrorCode tags err with an explicit ErrorCode while keeping its message
// and underlying error chain intact.
func WithErrorCode(code ErrorCode, err error) error {
	if err == nil {
		return nil
	}
	return &providerError{code: code, err: err}
}

func ErrorStatusCode(err error) (int, bool) {
	var statusError StatusCodeError
	if !errors.As(err, &statusError) {
		return 0, false
	}
	code := statusError.StatusCode()
	return code, code > 0
}

// contextLengthMarkers are the phrases providers use to say a request does
// not fit the context window of the model. There is no common error code, so
// the message is all there is to go by.
var contextLengthMarkers = []string{
	"context_length_exceeded",       // OpenAI and compatible: error code
	"maximum context length",        // OpenAI, DeepSeek, OpenRouter, vLLM
	"context window",                // OpenAI Responses, MiniMax
	"context limit",                 // Anthropic: input length and max_tokens exceed context limit
	"prompt is too long",            // Anthropic
	"input is too long",             // Bedrock
	"maximum prompt length",         // xAI
	"exceeds the maximum number of", // Gemini: input token count exceeds the maximum number of tokens allowed
	"range of input length",         // DashScope
	"exceed max message tokens",     // Volcengine
	"exceeded model token limit",    // Moonshot
	"prompt tokens too long",        // Qianfan
}

// IsContextLengthError reports whether a completion failed because the
// request is larger than the context window of the model: an error only a
// shorter request can fix.
func IsContextLengthError(err error) bool {
	if err == nil {
		return false
	}
	var coded CodedError
	if errors.As(err, &coded) && coded.ErrorCode() != "" {
		return coded.ErrorCode() == ErrCodeContextLength
	}
	// A rate limit or a provider failure may quote token counts too.
	if code, ok := ErrorStatusCode(err); ok && (code == 429 || code >= 500) {
		return false
	}
	message := strings.ToLower(err.Error())
	for _, marker := range contextLengthMarkers {
		if strings.Contains(message, marker) {
			return true
		}
	}
	return false
}

func ErrorRetryAfter(err error) (time.Duration, bool) {
	var retryError RetryAfterError
	if !errors.As(err, &retryError) {
		return 0, false
	}
	retryAfter := retryError.RetryAfterDuration()
	return retryAfter, retryAfter > 0
}

var quotaMarkers = []string{
	"insufficient_quota",
	"quota_exceeded",
	"arrearage",
	"insufficient balance",
	"credit balance is too low",
	"billing_hard_limit_reached",
}

var authMarkers = []string{
	"invalid_api_key",
	"authentication_error",
	"permission_error",
}

var rateLimitMarkers = []string{
	"rate_limit_exceeded",
	"rate_limit_error",
	"too many requests",
}

var overloadedMarkers = []string{
	"overloaded_error",
	"server_is_overloaded",
}

var contentFilterMarkers = []string{
	"content_filter",
	"content_policy_violation",
	"data_inspection_failed",
	"inappropriate content",
	"prohibited_content",
	"blocked by safety",
}

func containsAnyMarker(message string, markers []string) bool {
	for _, marker := range markers {
		if strings.Contains(message, marker) {
			return true
		}
	}
	return false
}

// ClassifyError maps a provider or model call error (including joined fallback
// errors) into a canonical ErrorCode.
func ClassifyError(err error) ErrorCode {
	if err == nil {
		return ""
	}
	leaves := unwrapLeafErrors(err)
	for i := len(leaves) - 1; i >= 0; i-- {
		if code := classifySingleError(leaves[i]); code != ErrCodeProvider {
			return code
		}
	}
	return ErrCodeProvider
}

// unwrapLeafErrors flattens multi-errors (such as errors.Join from fallback
// chains) while keeping each single-unwrap chain intact so errors.As/Is still
// sees wrapper metadata on that branch.
func unwrapLeafErrors(err error) []error {
	if err == nil {
		return nil
	}
	// If this node itself carries an explicit ErrorCode, do not split beneath it.
	if coded, ok := err.(CodedError); ok && coded.ErrorCode() != "" {
		return []error{err}
	}
	if multi, ok := err.(interface{ Unwrap() []error }); ok {
		var out []error
		for _, child := range multi.Unwrap() {
			out = append(out, unwrapLeafErrors(child)...)
		}
		if len(out) > 0 {
			return out
		}
	}
	return []error{err}
}

func classifySingleError(err error) ErrorCode {
	var coded CodedError
	if errors.As(err, &coded) && coded.ErrorCode() != "" {
		return coded.ErrorCode()
	}

	statusCode, _ := ErrorStatusCode(err)

	if errors.Is(err, context.DeadlineExceeded) || statusCode == http.StatusRequestTimeout || statusCode == http.StatusGatewayTimeout {
		return ErrCodeTimeout
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return ErrCodeTimeout
	}

	message := strings.ToLower(err.Error())

	if statusCode == http.StatusPaymentRequired || containsAnyMarker(message, quotaMarkers) {
		return ErrCodeQuota
	}
	if statusCode == http.StatusUnauthorized || statusCode == http.StatusForbidden || containsAnyMarker(message, authMarkers) {
		return ErrCodeAuth
	}
	if statusCode == http.StatusTooManyRequests || containsAnyMarker(message, rateLimitMarkers) {
		return ErrCodeRateLimited
	}
	if statusCode == http.StatusBadGateway || statusCode == http.StatusServiceUnavailable || statusCode == 529 || containsAnyMarker(message, overloadedMarkers) {
		return ErrCodeOverloaded
	}
	if statusCode == http.StatusRequestEntityTooLarge || IsContextLengthError(err) {
		return ErrCodeContextLength
	}
	if containsAnyMarker(message, contentFilterMarkers) {
		return ErrCodeContentFilter
	}
	if errors.Is(err, ErrInvalidMessage) || errors.Is(err, ErrUnsupported) ||
		statusCode == http.StatusBadRequest || statusCode == http.StatusNotFound || statusCode == http.StatusUnprocessableEntity {
		return ErrCodeInvalidRequest
	}
	return ErrCodeProvider
}
