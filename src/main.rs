use std::ops::RangeInclusive;

mod nn;

use rand::{self};

struct EvilPlant {
    spikes: u8,
    bulbs: u8,
    is_poison: bool,
}

fn get_random_sample_set(len: usize) -> Vec<EvilPlant> {
    let mut sample_set = Vec::new();
    for _ in 0..len {
        // generate random number 0-10 for spike count
        let spike_count = rand::random_range::<u8, RangeInclusive<u8>>(0..=10);

        // generate random number 0-10 for spike count
        let bulb_count = rand::random_range::<u8, RangeInclusive<u8>>(0..=10);

        // randomly determine if the plant is red based on the spike count (higher spike count means higher chance of being red)
        // let is_poison = rand::random_bool((spike_count + bulb_count) as f64 / 20.0); // base chance of 5% plus an additional chance based on spike count

        sample_set.push(EvilPlant {
            spikes: spike_count,
            bulbs: bulb_count,
            is_poison: spike_count + bulb_count > 10, // if the total count of spikes and bulbs is greater than 10, it's poisonous
        });
    }
    sample_set
}

fn step_activation(x: f32) -> f32 {
    if x > 0.5 { 1.0 } else { 0.0 }
}

fn sigmoid_activation(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // let plants = get_random_sample_set(1000);

    let mut plant_nn = nn::NN::new(vec![2, 4, 2], sigmoid_activation);

    for _ in 0..100000 {
        let plants = get_random_sample_set(10);
        let inputs = plants
            .iter()
            .map(|plant| vec![plant.spikes as f32, plant.bulbs as f32])
            .collect::<Vec<Vec<f32>>>();

        let targets = plants
            .iter()
            .map(|plant| vec![plant.is_poison as u8 as f32, !plant.is_poison as u8 as f32])
            .collect::<Vec<Vec<f32>>>();
        plant_nn.train(inputs.clone(), targets.clone(), 0.25);
    }

    let new_plants = get_random_sample_set(1000);

    let new_inputs = new_plants
        .iter()
        .map(|plant| vec![plant.spikes as f32, plant.bulbs as f32])
        .collect::<Vec<Vec<f32>>>();

    let new_targets = new_plants
        .iter()
        .map(|plant| vec![plant.is_poison as u8 as f32, !plant.is_poison as u8 as f32])
        .collect::<Vec<Vec<f32>>>();

    new_plants.iter().for_each(|plant| {
        let prediction = plant_nn.predict(vec![plant.spikes as f32, plant.bulbs as f32]);
        println!(
            "Plant with {} spikes and {} bulbs - prediction: {:?} is actually {} - {}",
            plant.spikes,
            plant.bulbs,
            prediction,
            if plant.is_poison {
                "poisonous"
            } else {
                "not poisonous"
            },
            if (prediction[0] > prediction[1]) == plant.is_poison {
                "✅"
            } else {
                "❌"
            }
        );
    });
    let percent_correct = plant_nn.test(new_inputs, new_targets);
    println!("NN accuracy on new plants: {:.2}%", percent_correct * 100.0);
    plant_nn.print_weights();

    Ok(())
}
