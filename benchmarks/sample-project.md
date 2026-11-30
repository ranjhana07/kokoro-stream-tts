# Tidewater: shipment tracking platform

> Fictional sample document for trying the Onboarding Assistant. The company, people and systems are invented.

## Overview

Tidewater is the internal platform that tracks every parcel the Example Freight Co. operations team moves between its depots and customers. Dispatchers use the Ops web app to plan routes and answer customer questions; drivers use the Driver mobile app to scan parcels and capture proof of delivery (POD). Tidewater replaced a set of spreadsheets and a nightly batch job in 2023, and today it handles about 180,000 tracking events a day.

## Goals

- Show the live status of every shipment within 30 seconds of a carrier or driver event.
- Predict an estimated time of arrival (ETA) for each open shipment and keep it fresh.
- Notify customers by SMS or email when a shipment is out for delivery, delayed or delivered.
- Keep a full, auditable history of every status change for at least seven years.

## Architecture

All traffic from the Ops web app and the Driver mobile app goes through the API gateway, which handles authentication (OAuth 2 with the company identity provider) and rate limiting. The gateway routes /v1/* requests to the Shipments API, a Go service that owns shipments, stops and manifests.

Partner carriers do not call us directly. Their status webhooks land on a small relay that writes each event to the carrier-events topic in Kafka. The Event ingester, a pool of Go workers, consumes that topic, normalizes the event, and upserts it into the Postgres database. When a status changes in a way the customer should hear about, the ingester publishes a message for the Notification service, which sends SMS and email through an external messaging provider and pushes updates to the Driver mobile app.

The Shipments API keeps hot lookups (shipment by tracking number, depot opening hours) in Redis with a five-minute TTL. Drivers upload POD photos straight to an object storage bucket using signed URLs issued by the Shipments API, so the photos never pass through our services.

ETAs come from the ETA model, a Python service that serves a gradient-boosted model trained on 18 months of delivery history. The Shipments API calls it whenever a stop changes; the model reads recent history from Postgres.

## Tech stack

- Go 1.22 for the Shipments API, the Event ingester and the Notification service
- Python 3.11 with LightGBM and FastAPI for the ETA model
- TypeScript and React for the Ops web app; React Native for the Driver mobile app
- Postgres 15, Redis 7, Kafka 3.6, S3-compatible object storage
- Kubernetes on the company cloud account, deployed with Argo CD; Terraform for infrastructure

## Data

Postgres holds shipments, stops, manifests and the append-only events table. Events are partitioned by month; partitions older than 13 months move to cold storage each quarter. Personally identifiable information (names, phone numbers, addresses) lives only in the customers table and is encrypted at rest. POD photos are kept for 18 months.

## Local setup

1. Install Docker Desktop, Go 1.22, Node 20 and Python 3.11.
2. Clone the tidewater monorepo and run `make bootstrap`; it starts Postgres, Redis and a single-node Kafka in Docker and loads seed data.
3. Run `make dev` to start the Shipments API on port 8080 and the Ops web app on port 5173.
4. Sign in with the seeded dispatcher account (dispatcher@example.test, password in the README of the monorepo).
5. To work on ETAs, run `make eta`; the first run downloads a 40 MB model snapshot.

## How we work

Work is tracked on the Tidewater board. Every change goes through a pull request with one approving review and a green CI run (unit tests, lint and a contract test against the gateway). We deploy to staging automatically on merge and to production twice a week, on Tuesday and Thursday mornings, after the on-call engineer checks the staging dashboards. Incidents follow the company runbook; the on-call rotation is weekly.

## Glossary

- POD: proof of delivery, a photo and signature captured by the driver at the door.
- Manifest: the ordered list of stops a driver will make in one run.
- Carrier event: a status update from a partner carrier, such as "arrived at hub".
- ETA: estimated time of arrival, predicted per stop by the ETA model.
- Depot: a physical site where parcels are sorted and loaded onto vans.

## Known risks

- The relay that receives carrier webhooks is a single instance; if it restarts, carriers retry, but some send events only once.
- The ETA model has not been retrained since spring and drifts during peak season.
- Notification costs grow with SMS volume; there is no per-customer rate limit yet.

## Your first week

- Get access to the monorepo, the Tidewater board and the staging cluster (ask in #tidewater-help).
- Run the platform locally and follow one shipment from a scanned parcel to a delivered notification.
- Read the last three incident reviews in the wiki.
- Pair with the on-call engineer for one deploy.
- Pick a starter ticket labeled good-first-issue.

## Who to ask

Priya (tech lead) for architecture questions, Tomasz for anything Kafka or ingestion, and Ana for the ETA model. These are fictional people.
