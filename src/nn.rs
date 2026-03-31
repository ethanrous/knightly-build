struct Layer {
    weights: Vec<Vec<f32>>,
    biases: Vec<f32>,

    cost_gradient_weights: Vec<Vec<f32>>,
    cost_gradient_biases: Vec<f32>,

    activation_fn: fn(f32) -> f32,
}

impl Layer {
    pub fn new(input_size: usize, output_size: usize, activation_fn: fn(f32) -> f32) -> Self {
        let weights = vec![vec![0.0; input_size]; output_size];
        let cost_gradient_weights = vec![vec![0.0; input_size]; output_size];

        let biases = vec![0.0; output_size];
        let cost_gradient_biases = vec![0.0; output_size];
        let mut layer = Layer {
            weights,
            biases,

            cost_gradient_weights,
            cost_gradient_biases,

            activation_fn,
        };

        layer.randomize_gradients();

        layer
    }

    fn randomize_gradients(&mut self) {
        for out_node in 0..self.biases.len() {
            for in_node in 0..self.weights[0].len() {
                self.cost_gradient_weights[out_node][in_node] = rand::random_range(-1.0..=1.0);
            }
            self.cost_gradient_biases[out_node] = rand::random_range(-1.0..=1.0);
        }
    }

    fn forward(&self, input: Vec<f32>) -> Vec<f32> {
        let mut output = vec![0.0; self.biases.len()];
        for out_node in 0..self.biases.len() {
            let mut sum = self.biases[out_node];
            for in_node in 0..input.len() {
                sum += self.weights[out_node][in_node] * input[in_node];
            }
            output[out_node] = (self.activation_fn)(sum);
        }
        output
    }

    fn apply_gradients(&mut self, learning_rate: f32) {
        for out_node in 0..self.biases.len() {
            for in_node in 0..self.weights[0].len() {
                self.weights[out_node][in_node] -=
                    learning_rate * self.cost_gradient_weights[out_node][in_node];
            }

            self.biases[out_node] -= learning_rate * self.cost_gradient_biases[out_node];
        }
    }
}

impl Clone for Layer {
    fn clone(&self) -> Self {
        Layer {
            weights: self.weights.clone(),
            cost_gradient_weights: self.cost_gradient_weights.clone(),
            biases: self.biases.clone(),
            cost_gradient_biases: self.cost_gradient_biases.clone(),
            activation_fn: self.activation_fn,
        }
    }
}

// Takes 2 generic arguments: the type of the input and the type of the output.
pub struct NN {
    layers: Vec<Layer>,
}

impl NN {
    pub fn new(layer_sizes: Vec<usize>, activation_function: fn(f32) -> f32) -> Self {
        let layers = layer_sizes
            .windows(2)
            .map(|w| Layer::new(w[0], w[1], activation_function))
            .collect();

        NN { layers }
    }

    fn calc(&self, inputs: Vec<f32>) -> Vec<f32> {
        self.layers
            .iter()
            .fold(inputs, |input, layer| layer.forward(input))
    }

    fn cost(&self, input: Vec<f32>, expected_output: Vec<f32>) -> f32 {
        let outputs = self.calc(input);
        outputs
            .iter()
            .zip(expected_output.iter())
            .map(|(o, e)| (o - e).powi(2))
            .sum::<f32>()
    }

    fn cost_all(&self, inputs: &Vec<Vec<f32>>, expected_outputs: &Vec<Vec<f32>>) -> f32 {
        inputs
            .iter()
            .zip(expected_outputs.iter())
            .map(|(i, e)| self.cost(i.clone(), e.clone()))
            .sum::<f32>()
            / inputs.len() as f32
    }

    pub fn train(&mut self, inputs: Vec<Vec<f32>>, targets: Vec<Vec<f32>>, learn_rate: f32) {
        let h = 0.0001; // small number for numerical gradient approximation
        let starting_cost = self.cost_all(&inputs, &targets);
        println!("Starting cost: {}", starting_cost);

        for layer_idx in 0..self.layers.len() {
            let num_inputs = self.layers[layer_idx].weights[0].len();
            let num_outputs = self.layers[layer_idx].weights.len();

            for in_node in 0..num_inputs {
                for out_node in 0..num_outputs {
                    // calculate cost gradient for this weight
                    self.layers[layer_idx].weights[out_node][in_node] += h;
                    let cost_delta = self.cost_all(&inputs, &targets) - starting_cost;
                    self.layers[layer_idx].weights[out_node][in_node] -= h; // reset weight

                    self.layers[layer_idx].cost_gradient_weights[out_node][in_node] =
                        cost_delta / h;
                }
            }

            let num_biases = self.layers[layer_idx].biases.len();
            for out_node in 0..num_biases {
                // calculate cost gradient for this bias
                self.layers[layer_idx].biases[out_node] += h;
                let delta_cost = self.cost_all(&inputs, &targets) - starting_cost;
                self.layers[layer_idx].biases[out_node] -= h; // reset bias

                self.layers[layer_idx].cost_gradient_biases[out_node] = delta_cost / h;
            }
        }

        self.layers
            .iter_mut()
            .for_each(|layer| layer.apply_gradients(learn_rate));
    }

    // test the neural network on a set of inputs and targets, returning the average cost
    pub fn test(&self, inputs: Vec<Vec<f32>>, targets: Vec<Vec<f32>>) -> f32 {
        1.0 - self.cost_all(&inputs, &targets)
    }

    pub fn predict(&self, input: Vec<f32>) -> Vec<f32> {
        self.calc(input)
    }

    pub fn print_weights(&self) {
        for (i, layer) in self.layers.iter().enumerate() {
            println!(
                "Layer {}: weights: {:?}, biases: {:?}",
                i, layer.weights, layer.biases
            );
        }
    }
}
