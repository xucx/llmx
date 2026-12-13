package openai

import (
	"encoding/json"
	"fmt"

	"github.com/xucx/llmx/types"
)

// Stored per connection. Each entry is a complete set of additional HTTP body
// fields, frozen when the provider is created and shared by concurrent requests.
type thinkLevels [11]map[string]json.RawMessage

func compileThinkLevels(args *types.ProviderThinkArgs) (*thinkLevels, error) {
	if args == nil {
		return nil, nil
	}
	var levels thinkLevels
	previous := -1
	for i, rule := range args.Levels {
		if rule.From == nil || *rule.From <= previous || *rule.From >= len(levels) {
			return nil, fmt.Errorf("think_args.levels[%d].from must be an integer from 0 to 10 in strictly increasing order", i)
		}
		if rule.Params == nil {
			return nil, fmt.Errorf("think_args.levels[%d].params must be an object", i)
		}
		params := make(map[string]json.RawMessage, len(rule.Params))
		for key, value := range rule.Params {
			switch key {
			case "model", "messages", "stream", "stream_options", "tools", "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop":
				return nil, fmt.Errorf("think_args.levels[%d].params cannot override completion field %q", i, key)
			}
			b, err := json.Marshal(value)
			if err != nil {
				return nil, fmt.Errorf("think_args.levels[%d].params[%q]: %w", i, key, err)
			}
			params[key] = b
		}
		previous = *rule.From
		levels[previous] = params
	}
	if levels[1] == nil {
		return nil, fmt.Errorf("think_args.levels requires a positive range starting at 1")
	}
	for i := 2; i < len(levels); i++ {
		if levels[i] == nil {
			levels[i] = levels[i-1]
		}
	}
	return &levels, nil
}
