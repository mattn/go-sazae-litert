// Command go-sazae-litert predicts the hand Sazae-san will play in next
// week's janken from the last three broadcasts, with the trained .tflite
// model run with LiteRT, and tells you what to play against her.
//
// With no arguments it reads the broadcast history (data/sazae.csv, see
// cmd/fetch) and predicts the hand after the most recent broadcast. It can
// also be given the last three hands explicitly, oldest first.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/mattn/go-litert"

	"github.com/mattn/go-sazae-litert/sazae"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func main() {
	modelPath := flag.String("model", "sazae_model.tflite", "path to model file")
	dataPath := flag.String("data", "data/sazae.csv", "broadcast history CSV (see cmd/fetch)")
	all := flag.Bool("all", false, "print the probability of every hand, not just the winner")
	flag.Parse()

	var hands [sazae.Window]int
	switch flag.NArg() {
	case 0:
		recs, err := sazae.Load(*dataPath)
		if err != nil {
			log.Fatalf("%v (run `go run ./cmd/fetch` first, or give the last %d hands as arguments)", err, sazae.Window)
		}
		if len(recs) < sazae.Window {
			log.Fatalf("%s: want at least %d broadcasts", *dataPath, sazae.Window)
		}
		for i := range hands {
			r := recs[len(recs)-sazae.Window+i]
			hands[i] = r.Hand
			fmt.Printf("%s: %s\n", r.Date.Format("2006-01-02"), sazae.Names[r.Hand])
		}
	case sazae.Window:
		for i, arg := range flag.Args() {
			h, err := sazae.Parse(arg)
			if err != nil {
				log.Fatal(err)
			}
			hands[i] = h
		}
	default:
		fmt.Fprintf(os.Stderr, "usage: go-sazae-litert [-model sazae_model.tflite] [-all] [<hand> <hand> <hand>]\n")
		fmt.Fprintf(os.Stderr, "give the last %d hands oldest first (グー, チョキ or パー), or nothing to use %s\n", sazae.Window, *dataPath)
		os.Exit(2)
	}

	// Only errors: by default the runtime logs every accelerator it probes.
	env, err := litert.NewEnvironment(litert.WithMinLogSeverity(litert.LogError))
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	// Run on the CPU through XNNPACK, LiteRT's default CPU kernels.
	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := options.SetCPUOptions(litert.CPUOptions{KernelMode: litert.CPUKernelModeDelegate}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	x := sazae.Encode(hands)
	if err := litert.Write(inputs[0], x[:]); err != nil {
		log.Fatal(err)
	}
	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Fatal("cannot run model: ", err)
	}
	p, err := litert.Read[float32](outputs[0])
	if err != nil {
		log.Fatal(err)
	}
	label := argmax(p)
	fmt.Printf("次のサザエさんの手: %s (%.1f%%) → 出すべき手: %s\n",
		sazae.Names[label], p[label]*100, sazae.Names[sazae.Beats(label)])
	if *all {
		for i, name := range sazae.Names {
			fmt.Printf("  %-6s %5.1f%%\n", name, p[i]*100)
		}
	}
}
