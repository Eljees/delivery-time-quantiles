# Datasets

This repository bundles **no data**. The quickstart and tests use the
built-in synthetic generator. Adapters exist for public datasets; download
them from their official sources and follow their licences.

## Synthetic generator (built in)

`generate_synthetic(n, seed)` creates deliveries across three synthetic
cities where delivery time depends on distance, rush hour, city speed,
package load, and zone density, with log-normal noise. It exists for
offline development and benchmarking. Synthetic metrics demonstrate the
toolkit; they say nothing about any real delivery network.

## Amazon Last Mile Routing Challenge

Public route data released for the Amazon Last Mile Routing Research
Challenge (MIT / Amazon). `load_amazon_lastmile("route_data.json")` maps
station and stop records onto the toolkit schema, using per-stop service
time as the target proxy when present. Note the challenge target is route
quality, not per-order delivery time; treat the adapter as a starting
point and document any target definition you use.

## LaDe

LaDe is a public last-mile delivery dataset from Cainiao (parcel and
courier records across Chinese cities). `load_lade_csv(path)` maps common
LaDe column variants onto the toolkit schema and derives
`delivery_minutes` from accept and delivery timestamps when both exist.
Column names differ between releases; the adapter raises a clear error
listing what it looked for.

## Your own data

Map your extract onto the toolkit schema (see README) and validate with
`delivery_time_quantiles.validate`. Do not commit operational data to a
public repository.
