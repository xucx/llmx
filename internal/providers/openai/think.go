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
	if err := args.Validate(); err != nil {
		return nil, err
	}
	var levels thinkLevels
	for i, rule := range args.Levels {
		params := make(map[string]json.RawMessage, len(rule.Params))
		for key, value := range rule.Params {
			b, err := json.Marshal(value)
			if err != nil {
				return nil, fmt.Errorf("think_args.levels[%d].params[%q]: %w", i, key, err)
			}
			params[key] = b
		}
		levels[*rule.From] = params
	}
	for i := 2; i < len(levels); i++ {
		if levels[i] == nil {
			levels[i] = levels[i-1]
		}
	}
	return &levels, nil
}
